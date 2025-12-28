"""
Multimodal SFT Training with StatefulDataLoader

Modified from train.py to add checkpoint resumption support.
Author: Leo Wang (@leobwang)

=============================================================================
CHANGES FROM train.py:
=============================================================================

1. IMPORTS & SETUP (Lines 1-25)
   - Added: gc for memory cleanup
   - Added: StatefulDataLoader import
   - Added: PIL Image for image resizing
   - Added: FIXED_IMAGE_SIZE constant (448x448)
   - Added: MPS memory caching disabled via env var

2. MEMORY MANAGEMENT (Lines 27-36)
   - Added: clear_memory() function for aggressive cache cleanup
   - Supports both CUDA and MPS devices

3. DATASET CLASS (Lines 62-179)
   - Added: Error handling wrapper in __getitem__
   - Added: _get_fallback_sample() for graceful degradation
   - Changed: Load PIL Images instead of passing paths
   - Changed: Resize images to FIXED_IMAGE_SIZE for proper batching
   - Added: Image existence validation with warnings

4. COLLATE FUNCTION (Lines 182-231)
   - Updated docstring explaining fixed-size batching
   - (Original logic preserved - works now that images are same size)

5. TRAINING CONFIG (Lines 234-248)
   - Changed: batch_size from 2 to 4 (with proper batching)
   - Changed: resume_from_checkpoint points to checkpoint dir
   - Added: Comment explaining batch size choice

6. DEVICE SELECTION (Line 263)
   - Added: MPS device support for Apple Silicon

7. MODEL SETUP (Lines 271-292)
   - Added: gradient_checkpointing_enable() for memory savings

8. DATALOADER (Lines 315-325)
   - Changed: DataLoader → StatefulDataLoader
   - Added: num_workers=8 for parallel loading
   - Added: pin_memory=True for faster GPU transfer
   - Added: prefetch_factor=2 for prefetching

9. CHECKPOINT LOADING (Lines 400-404)
   - Added: Load dataloader state from dataloader.parquet
   - Added: Print dataloader state on resume

10. TRAINING LOOP (Lines 413-436)
    - Added: Try-except for image/token mismatch errors
    - Changed: loss_value captured before deletion
    - Added: clear_memory() calls after each step
    - Changed: non_blocking=False for tensor transfer

11. OPTIMIZER STEP (Lines 438-488)
    - Added: clear_memory() after optimizer step
    - Added: writer.flush() to prevent buffer growth
    - Added: Save dataloader.parquet in checkpoint

12. FINAL CHECKPOINT (Lines 500-501)
    - Added: Print dataloader state when saving

=============================================================================
"""

# ===========================================================================
# CHANGE 1: Disable MPS memory caching to prevent OOM on Apple Silicon
# Original: Not present
# ===========================================================================
import os
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

import torch
import gc  # CHANGE 1: Added gc for memory cleanup (not in original)
from torch.utils.data import Dataset, DataLoader
from stateful_dataloader import StatefulDataLoader  # CHANGE 1: Added StatefulDataLoader import
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, AutoTokenizer
from tqdm import tqdm
from datasets import load_dataset
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from dataclasses import dataclass
from typing import Optional
from PIL import Image  # CHANGE 1: Added PIL for image resizing

# ===========================================================================
# CHANGE 1: Fixed image size to enable proper batching
# Original: Images passed as paths with variable sizes
# Problem: Variable image sizes caused token/feature count mismatch in batching
# Solution: Resize all images to fixed dimensions
# ===========================================================================
FIXED_IMAGE_SIZE = (448, 448)  # Can increase to (896, 896) for higher quality


# ===========================================================================
# CHANGE 2: Memory cleanup function
# Original: Only torch.cuda.empty_cache() in checkpoint saving
# New: Aggressive memory cleanup supporting MPS and CUDA
# ===========================================================================
def clear_memory(device):
    """Aggressively clear memory for MPS/CUDA devices."""
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@dataclass
class OptimizerConfig:
    """Base optimizer configuration.

    Args:
        lr (float): learning rate. Must be specified.
        lr_warmup_steps_ratio (float): Warmup steps ratio; total steps will be injected at runtime.
        total_training_steps (int): Total training steps (must be overridden at runtime).
        weight_decay (float): Weight decay factor.
        lr_warmup_steps (Optional[int]): Number of warmup steps; None delegates to lr_warmup_steps_ratio.
        min_lr (float): Minimum learning rate for decay (as a fraction of initial lr or absolute value).
    """

    lr: float = 1e-3
    lr_warmup_steps_ratio: float = 0.0
    total_training_steps: int = -1
    weight_decay: float = 0.01
    lr_warmup_steps: Optional[int] = -1
    betas: tuple[float, float] = (0.9, 0.999)
    clip_grad: float = 1.0
    min_lr: float = 0.0


class MultimodalSFTDataset(Dataset):
    """Simple dataset for multimodal SFT training"""
    def __init__(self, data, processor, max_seq_len=2048):
        self.data = data
        self.processor = processor
        self.max_seq_len = max_seq_len
    
    def __len__(self):
        return len(self.data)
    
    # =======================================================================
    # CHANGE 3: Added error handling wrapper
    # Original: Direct implementation in __getitem__
    # New: Try-except wrapper with fallback sample on failure
    # Reason: Some samples have corrupt/missing images that would crash training
    # =======================================================================
    def __getitem__(self, idx):
        try:
            return self._get_item_impl(idx)
        except Exception as e:
            # Log the error and return a text-only fallback sample
            print(f"Warning: Failed to process sample {idx}: {e}. Using fallback text-only sample.")
            return self._get_fallback_sample()
    
    # =======================================================================
    # CHANGE 3: Fallback sample for failed image processing
    # Original: Not present
    # New: Returns a minimal sample with all labels masked (zero loss contribution)
    # =======================================================================
    def _get_fallback_sample(self):
        """Return a minimal text-only sample as fallback when processing fails."""
        fallback_messages = [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            {"role": "assistant", "content": "Hello!"}
        ]
        full_text = self.processor.apply_chat_template(
            fallback_messages, tokenize=False, add_generation_prompt=False
        )
        inputs = self.processor(text=[full_text], images=None, return_tensors="pt", padding=True)
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        labels = inputs['input_ids'].clone()
        labels[:] = -100  # Mask everything so this sample contributes no loss
        inputs['labels'] = labels
        return inputs
    
    # =======================================================================
    # CHANGE 3: Refactored implementation with image resizing
    # Original: Passed image paths directly to processor
    # New: Load images, resize to fixed size, pass PIL objects
    # Reason: Fixed-size images enable proper batching without token mismatch
    # =======================================================================
    def _get_item_impl(self, idx):
        item = self.data[idx]
        # item['image'] could be a list of image paths or empty
        
        # Handle empty or missing images
        images = None  # Will hold PIL Image objects (CHANGE: was image_paths)
        if item['image'] and len(item['image']) > 0:
            # CHANGE: Path now relative to ./data/ instead of hardcoded path
            image_paths = [os.path.join("./data/", img) for img in item['image']]
            
            # CHANGE 3: Load and resize images to fixed size for proper batching
            # Original: Just passed paths, processor loaded variable-size images
            loaded_images = []
            for img_path in image_paths:
                if os.path.exists(img_path):
                    try:
                        img = Image.open(img_path).convert("RGB")
                        # Resize to fixed dimensions to ensure same grid size across batch
                        img = img.resize(FIXED_IMAGE_SIZE, Image.Resampling.LANCZOS)
                        loaded_images.append(img)
                    except Exception as e:
                        print(f"Warning: Failed to load image {img_path}: {e}")
                else:
                    print(f"Warning: Image not found: {img_path}")
            
            if loaded_images:
                images = loaded_images
                content = [{"type": "image", "image": img} for img in images]
                content.append({"type": "text", "text": item['question']})
            else:
                # All images missing/failed, treat as text-only
                content = [{"type": "text", "text": item['question']}]
        else:
            # Text-only sample (no images)
            content = [{"type": "text", "text": item['question']}]
        
        # Create prompt-only messages (without assistant response) to find where to mask
        prompt_messages = [
            {"role": "user", "content": content},
        ]
        
        # Full messages with assistant response
        full_messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": item['answer']}
        ]
        
        # Get prompt text (to calculate prompt length for masking)
        prompt_text = self.processor.apply_chat_template(
            prompt_messages, tokenize=False, add_generation_prompt=True
        )
        
        # Get full text
        full_text = self.processor.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False
        )
        
        # Tokenize prompt to get prompt length
        # CHANGE 3: Pass images (PIL objects) instead of image_paths
        prompt_inputs = self.processor(
            text=[prompt_text], images=images, return_tensors="pt", padding=False
        )
        prompt_len = prompt_inputs['input_ids'].shape[1]
        
        # Tokenize full sequence
        # CHANGE 3: Pass images (PIL objects) instead of image_paths
        inputs = self.processor(
            text=[full_text], images=images, return_tensors="pt", padding=True
        )
        
        # Remove batch dimension
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        
        # Truncate to max_seq_len
        if inputs['input_ids'].shape[0] > self.max_seq_len:
            for key in ['input_ids', 'attention_mask']:
                if key in inputs:
                    inputs[key] = inputs[key][:self.max_seq_len]
            prompt_len = min(prompt_len, self.max_seq_len)
        
        # Create labels: mask prompt tokens with -100, keep only response tokens for loss
        labels = inputs['input_ids'].clone()
        labels[:prompt_len] = -100  # Mask prompt (question) tokens - CrossEntropyLoss default ignores -100
        inputs['labels'] = labels
        
        return inputs


# ===========================================================================
# CHANGE 4: Updated collate function docstring
# Original: Basic docstring
# New: Explains that fixed-size images enable proper batching
# ===========================================================================
def collate_fn(batch, pad_token_id=0):
    """Collate function that properly batches samples.
    
    Since all images are now resized to FIXED_IMAGE_SIZE, they produce identical
    grid dimensions, allowing proper batching without token/feature mismatch.
    """
    # Find max length in batch
    max_len = max([item['input_ids'].shape[0] for item in batch])
    
    batch_dict = {}
    keys = batch[0].keys()
    
    for key in keys:
        if key in ['input_ids', 'attention_mask', 'labels']:
            # Pad sequences
            padded = []
            for item in batch:
                pad_len = max_len - item[key].shape[0]
                if key == 'labels':
                    pad_value = -100  # Ignored by loss
                elif key == 'input_ids':
                    pad_value = pad_token_id  # Use actual pad token
                else:  # attention_mask
                    pad_value = 0  # 0 means "don't attend to this position"
                padded_tensor = torch.nn.functional.pad(item[key], (0, pad_len), value=pad_value)
                padded.append(padded_tensor)
            batch_dict[key] = torch.stack(padded)
        elif key == 'pixel_values':
            # Only include pixel_values if all items have it
            if all('pixel_values' in item for item in batch):
                batch_dict[key] = torch.cat([item[key] for item in batch], dim=0)
        elif key == 'image_grid_thw':
            # Concatenate image grid info, ensure 2D shape [num_images, 3]
            if all('image_grid_thw' in item for item in batch):
                tensors = []
                for item in batch:
                    t = item[key]
                    # Ensure 2D: [num_images, 3]
                    if t.dim() == 1:
                        t = t.unsqueeze(0)
                    tensors.append(t)
                batch_dict[key] = torch.cat(tensors, dim=0)
        else:
            # Try to stack other tensors
            try:
                batch_dict[key] = torch.stack([item[key] for item in batch])
            except:
                pass  # Skip keys that can't be stacked
    
    return batch_dict


def train():
    # ===========================================================================
    # CHANGE 5: Training configuration changes
    # ===========================================================================
    # Hyperparameters
    model_name = "Qwen/Qwen3-VL-2B-Instruct"  # Using 2B as 4B may not be available
    num_epochs = 1
    # CHANGE 5: batch_size 2 → 4
    # Original: batch_size = 2 (couldn't batch images properly)
    # New: batch_size = 4 (proper batching with fixed-size images uses more VRAM)
    batch_size = 4
    gradient_accumulation_steps = 4
    max_seq_len = 4096  # Maximum sequence length for truncation
    save_dir = "./checkpoints"
    save_steps = 10  # Save checkpoint every N global steps
    log_steps = 1  # Print loss every N steps
    log_dir = "./logs"  # TensorBoard log directory
    dataset_name = "TIGER-Lab/VisualWebInstruct"
    subdataset = "visualwebinstruct"  # Set to None or remove if not needed
    # CHANGE 5: Added checkpoint path for resume testing
    # Original: resume_from_checkpoint = None
    resume_from_checkpoint = "./checkpoints/checkpoint-step-100"
    
    # Initialize OptimizerConfig
    optimizer_config = OptimizerConfig(
        lr=2e-5,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        clip_grad=1.0,
        lr_warmup_steps_ratio=0.1,  # 10% of total steps for warmup
        total_training_steps=-1,  # Will be calculated below
        lr_warmup_steps=0,
        min_lr=1e-7,  # Minimum learning rate
    )
    
    # ===========================================================================
    # CHANGE 6: Device selection with MPS support
    # Original: device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # New: Added MPS device support for Apple Silicon
    # ===========================================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize TensorBoard writer
    run_name = f"multimodal_sft_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=os.path.join(log_dir, run_name))
    print(f"TensorBoard logs will be saved to: {os.path.join(log_dir, run_name)}")
    
    # Load model and processor
    print("Loading model and processor...")
    
    # Check if resuming from checkpoint
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        print(f"Resuming from checkpoint: {resume_from_checkpoint}")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            resume_from_checkpoint,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(resume_from_checkpoint)
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_name)
    
    os.makedirs(save_dir, exist_ok=True)
    
    # ===========================================================================
    # CHANGE 7: Enable gradient checkpointing for memory savings
    # Original: Not present
    # New: Trades compute for memory, allowing larger batch sizes
    # ===========================================================================
    model.gradient_checkpointing_enable()
    
    # Get pad token id for collate function
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id  # Fallback to eos if no pad token
    print(f"Using pad_token_id: {pad_token_id}")
    
    # Prepare dummy data (replace with your actual dataset)
    # data = [{'image': PIL_Image, 'text': 'question', 'label': 'answer'}, ...]
    if subdataset:
        raw_dataset = load_dataset(dataset_name, subdataset)
    else:
        raw_dataset = load_dataset(dataset_name)
    data = raw_dataset['train']  # Adjust split as needed
    
    # Create dataset and dataloader
    dataset = MultimodalSFTDataset(data, processor, max_seq_len=max_seq_len)
    
    # Create collate function with pad_token_id
    from functools import partial
    collate_fn_with_pad = partial(collate_fn, pad_token_id=pad_token_id)
    
    # ===========================================================================
    # CHANGE 8: Replace DataLoader with StatefulDataLoader
    # Original:
    #   dataloader = DataLoader(
    #       dataset, batch_size=batch_size, shuffle=True,
    #       collate_fn=collate_fn_with_pad, num_workers=0
    #   )
    # New: StatefulDataLoader with parallel loading for better GPU utilization
    # ===========================================================================
    dataloader = StatefulDataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn_with_pad,
        num_workers=8,       # CHANGE 8: Enable parallel data loading (was 0)
        pin_memory=True,     # CHANGE 8: Faster CPU→GPU transfer
        prefetch_factor=2,   # CHANGE 8: Prefetch batches per worker
    )
    
    # Calculate total training steps and update optimizer config
    steps_per_epoch = len(dataloader) // gradient_accumulation_steps
    optimizer_config.total_training_steps = steps_per_epoch * num_epochs
    
    # Calculate warmup steps if not explicitly set
    if optimizer_config.lr_warmup_steps == -1:
        optimizer_config.lr_warmup_steps = int(
            optimizer_config.total_training_steps * optimizer_config.lr_warmup_steps_ratio
        )
    
    print(f"Total training steps: {optimizer_config.total_training_steps}")
    print(f"Warmup steps: {optimizer_config.lr_warmup_steps}")
    print(f"Optimizer config: lr={optimizer_config.lr}, min_lr={optimizer_config.min_lr}, "
          f"weight_decay={optimizer_config.weight_decay}, "
          f"betas={optimizer_config.betas}, clip_grad={optimizer_config.clip_grad}")
    
    # Create optimizer using OptimizerConfig
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=optimizer_config.lr,
        weight_decay=optimizer_config.weight_decay,
        betas=optimizer_config.betas
    )
    
    # Create learning rate scheduler with warmup and cosine decay to min_lr
    from torch.optim.lr_scheduler import LambdaLR
    import math
    
    def lr_lambda(current_step: int):
        if current_step < optimizer_config.lr_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, optimizer_config.lr_warmup_steps))
        
        # Cosine decay from max lr to min_lr after warmup
        progress = (current_step - optimizer_config.lr_warmup_steps) / max(
            1, optimizer_config.total_training_steps - optimizer_config.lr_warmup_steps
        )
        progress = min(progress, 1.0)  # Clamp to [0, 1]
        
        # Cosine annealing from 1.0 to min_lr_ratio
        min_lr_ratio = optimizer_config.min_lr / optimizer_config.lr
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    
    scheduler = LambdaLR(optimizer, lr_lambda)
    
    # Load checkpoint state if resuming
    starting_epoch = 0
    global_step = 0
    
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        print("Loading training state from checkpoint...")
        
        # Load optimizer state
        optimizer_path = os.path.join(resume_from_checkpoint, "optimizer.pt")
        if os.path.exists(optimizer_path):
            optimizer.load_state_dict(torch.load(optimizer_path, map_location=device))
            print("Optimizer state loaded")
        
        # Load scheduler state
        scheduler_path = os.path.join(resume_from_checkpoint, "scheduler.pt")
        if os.path.exists(scheduler_path):
            scheduler.load_state_dict(torch.load(scheduler_path, map_location=device))
            print("Scheduler state loaded")
        
        # Load training state
        training_state_path = os.path.join(resume_from_checkpoint, "training_state.pt")
        if os.path.exists(training_state_path):
            training_state = torch.load(training_state_path, map_location=device)
            global_step = training_state.get('global_step', 0)
            starting_epoch = training_state.get('epoch', 0)
            print(f"Resuming from epoch {starting_epoch}, global step {global_step}")
            
        # ===================================================================
        # CHANGE 9: Load dataloader state for exact position resume
        # Original: Not present (dataloader restarted from beginning)
        # New: Load sampler position and shuffle permutation
        # ===================================================================
        dataloader_state_path = os.path.join(resume_from_checkpoint, "dataloader.parquet")
        if os.path.exists(dataloader_state_path):
            dataloader.load_ckpt(dataloader_state_path)
            print(f"Resuming from dataloader state {dataloader.state_str()}")
    
    # Training loop
    model.train()
    
    for epoch in range(starting_epoch, num_epochs):
        epoch_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            # ===========================================================================
            # CHANGE 10: non_blocking=False for reliable tensor transfer
            # Original: batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v ...}
            # New: Explicit non_blocking=False for stability
            # ===========================================================================
            batch = {k: v.to(device, non_blocking=False) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # ===========================================================================
            # CHANGE 10: Try-except for image/token mismatch handling
            # Original: outputs = model(**batch) with no error handling
            # New: Catch and skip batches with token/feature mismatch
            # ===========================================================================
            try:
                outputs = model(**batch)
                loss = outputs.loss / gradient_accumulation_steps
            except ValueError as e:
                if "Image features and image tokens do not match" in str(e):
                    print(f"Warning: Skipping batch at step {step} due to image/token mismatch: {e}")
                    del batch
                    clear_memory(device)
                    continue
                else:
                    raise
            
            # Backward pass
            loss.backward()
            
            # ===========================================================================
            # CHANGE 10: Capture loss value before deleting tensors
            # Original: Used loss.item() after backward
            # New: Save to loss_value first, then delete for memory cleanup
            # ===========================================================================
            loss_value = loss.item()
            del outputs, loss, batch
            clear_memory(device)  # CHANGE 10: Clear cache EVERY step
            
            # Update weights
            if (step + 1) % gradient_accumulation_steps == 0:
                # Gradient clipping using OptimizerConfig
                torch.nn.utils.clip_grad_norm_(model.parameters(), optimizer_config.clip_grad)
                optimizer.step()
                scheduler.step()  # Update learning rate
                optimizer.zero_grad(set_to_none=True)  # set_to_none=True saves memory
                global_step += 1
                
                # CHANGE 11: Clear cache after optimizer step
                clear_memory(device)
                
                current_loss = loss_value * gradient_accumulation_steps  # CHANGE 10: Use loss_value
                current_lr = scheduler.get_last_lr()[0]
                
                # Log to TensorBoard
                writer.add_scalar('train/loss', current_loss, global_step)
                writer.add_scalar('train/learning_rate', current_lr, global_step)
                writer.flush()  # CHANGE 11: Flush every step to prevent buffer growth
                
                # Log loss every log_steps
                if global_step % log_steps == 0:
                    print(f"Step {global_step} | Loss: {current_loss:.4f} | LR: {current_lr:.2e}")
                
                # Save checkpoint by steps
                if global_step % save_steps == 0:
                    checkpoint_path = os.path.join(save_dir, f"checkpoint-step-{global_step}")
                    # CHANGE 11: Print dataloader state in checkpoint message
                    print(f"Saving checkpoint to {checkpoint_path} | dataloader state: {dataloader.state_str()}")
                    
                    model.save_pretrained(checkpoint_path)
                    processor.save_pretrained(checkpoint_path)
                    
                    # Save optimizer state
                    torch.save(optimizer.state_dict(), os.path.join(checkpoint_path, "optimizer.pt"))
                    
                    # Save scheduler state
                    torch.save(scheduler.state_dict(), os.path.join(checkpoint_path, "scheduler.pt"))
                    
                    # Save training state
                    torch.save({
                        'global_step': global_step,
                        'epoch': epoch,
                    }, os.path.join(checkpoint_path, "training_state.pt"))
                    
                    # =========================================================
                    # CHANGE 11: Save dataloader state for resume
                    # Original: Not present
                    # New: Save sampler position and shuffle permutation
                    # =========================================================
                    dataloader.save_ckpt(os.path.join(checkpoint_path, "dataloader.parquet"))
                    
                    print(f"Checkpoint saved successfully")
                    
                    # Clear cache after saving
                    clear_memory(device)  # CHANGE 11: Use clear_memory instead of just empty_cache
            
            epoch_loss += loss_value * gradient_accumulation_steps  # CHANGE 10: Use loss_value
            progress_bar.set_postfix({'loss': f'{loss_value * gradient_accumulation_steps:.4f}', 'step': global_step})
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        # Log epoch-level metrics to TensorBoard
        writer.add_scalar('train/epoch_loss', avg_loss, epoch + 1)
    
    # Save final checkpoint
    checkpoint_path = os.path.join(save_dir, f"checkpoint-final-step-{global_step}")
    # CHANGE 12: Print dataloader state in final checkpoint message
    print(f"Saving final checkpoint to {checkpoint_path} | dataloader state: {dataloader.state_str()}")
    
    model.save_pretrained(checkpoint_path)
    processor.save_pretrained(checkpoint_path)
    
    # Save optimizer state
    torch.save(optimizer.state_dict(), os.path.join(checkpoint_path, "optimizer.pt"))
    
    # Save scheduler state
    torch.save(scheduler.state_dict(), os.path.join(checkpoint_path, "scheduler.pt"))
    
    # Save training state
    torch.save({
        'global_step': global_step,
        'epoch': num_epochs,
    }, os.path.join(checkpoint_path, "training_state.pt"))
    
    print(f"Final checkpoint saved successfully")
    
    # Close TensorBoard writer
    writer.close()
    print(f"TensorBoard logs saved. Run 'tensorboard --logdir={log_dir}' to view.")
    
    print("Training completed!")


if __name__ == "__main__":
    train()
