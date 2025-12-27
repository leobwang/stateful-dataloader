# Modified from train.py with StatefulDataLoader
# By Leo Wang @leobwang
import torch
from torch.utils.data import Dataset, DataLoader
from stateful_dataloader import StatefulDataLoader
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, AutoTokenizer
from tqdm import tqdm
import os
from datasets import load_dataset
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime
from dataclasses import dataclass
from typing import Optional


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
    
    def __getitem__(self, idx):
        item = self.data[idx]
        # item['image'] could be a list of image paths or empty
        
        # Handle empty or missing images
        if item['image'] and len(item['image']) > 0:
            image_paths = [os.path.join("./multimodal_sft/data/", img) for img in item['image']] # adjust base path as needed
            content = [{"type": "image", "image": img_path} for img_path in image_paths]
            content.append({"type": "text", "text": item['question']}) # only applies to visualwebinstruct dataset
        else:
            # Text-only sample (no images)
            image_paths = None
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
        prompt_inputs = self.processor(
            text=[prompt_text], images=image_paths, return_tensors="pt", padding=False
        )
        prompt_len = prompt_inputs['input_ids'].shape[1]
        
        # Tokenize full sequence
        inputs = self.processor(
            text=[full_text], images=image_paths, return_tensors="pt", padding=True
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


def collate_fn(batch, pad_token_id=0):
    """Custom collate function to handle variable length sequences and optional images"""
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
    # Hyperparameters
    model_name = "Qwen/Qwen3-VL-2B-Instruct"  # Using 2B as 4B may not be available
    num_epochs = 1
    batch_size = 2
    gradient_accumulation_steps = 4
    max_seq_len = 4096  # Maximum sequence length for truncation
    save_dir = "./checkpoints"
    save_steps = 10  # Save checkpoint every N global steps
    log_steps = 1  # Print loss every N steps
    log_dir = "./logs"  # TensorBoard log directory
    dataset_name = "TIGER-Lab/VisualWebInstruct"
    subdataset = "visualwebinstruct"  # Set to None or remove if not needed
    resume_from_checkpoint = None  # Set to checkpoint path to resume, e.g., "./checkpoints/checkpoint-step-1000"
    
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
    
    # Device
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
    
    # @leobwang: using custom StatefulDataLoader
    dataloader = StatefulDataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        collate_fn=collate_fn_with_pad,
        num_workers=0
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
            
        # @leobwang: load dataloader state
        dataloader_state_path = os.path.join(resume_from_checkpoint, "dataloader.parquet")
        if os.path.exists(dataloader_state_path):
            dataloader.load_ckpt(dataloader_state_path)
            print(f"Resuming from dataloader state {dataloader.batch_sampler.sampler.index} / {dataloader.batch_sampler.sampler.length}")
    
    # Training loop
    model.train()
    
    for epoch in range(starting_epoch, num_epochs):
        epoch_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                        
            outputs = model(**batch)
            loss = outputs.loss / gradient_accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update weights
            if (step + 1) % gradient_accumulation_steps == 0:
                # Gradient clipping using OptimizerConfig
                torch.nn.utils.clip_grad_norm_(model.parameters(), optimizer_config.clip_grad)
                optimizer.step()
                scheduler.step()  # Update learning rate
                optimizer.zero_grad(set_to_none=True)  # set_to_none=True saves memory
                global_step += 1
                
                current_loss = loss.item() * gradient_accumulation_steps
                current_lr = scheduler.get_last_lr()[0]
                
                # Log to TensorBoard
                writer.add_scalar('train/loss', current_loss, global_step)
                writer.add_scalar('train/learning_rate', current_lr, global_step)
                
                # Log loss every log_steps
                if global_step % log_steps == 0:
                    print(f"Step {global_step} | Loss: {current_loss:.4f} | LR: {current_lr:.2e}")
                
                # Save checkpoint by steps
                if global_step % save_steps == 0:
                    checkpoint_path = os.path.join(save_dir, f"checkpoint-step-{global_step}")
                    print(f"Saving checkpoint to {checkpoint_path}")
                    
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
                    
                    # @leobwang: save dataloader state
                    dataloader.save_ckpt(os.path.join(checkpoint_path, "dataloader.parquet"))
                    
                    print(f"Checkpoint saved successfully")
                    
                    # Clear cache after saving
                    torch.cuda.empty_cache() if device.type == "cuda" else torch.mps.empty_cache() if device.type == "mps" else None
            
            epoch_loss += loss.item() * gradient_accumulation_steps
            progress_bar.set_postfix({'loss': f'{loss.item() * gradient_accumulation_steps:.4f}', 'step': global_step})
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} - Average Loss: {avg_loss:.4f}")
        
        # Log epoch-level metrics to TensorBoard
        writer.add_scalar('train/epoch_loss', avg_loss, epoch + 1)
    
    # Save final checkpoint
    checkpoint_path = os.path.join(save_dir, f"checkpoint-final-step-{global_step}")
    print(f"Saving final checkpoint to {checkpoint_path}")
    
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