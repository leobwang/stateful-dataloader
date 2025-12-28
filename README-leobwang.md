# Stateful DataLoader Implementation

**Author:** Leo Wang (@leobwang)

## Overview

This implementation provides a **StatefulDataLoader** that enables true checkpoint resumption for multimodal LLM training. The key innovation is tracking the exact data position during training, allowing interruption and resumption without data duplication or skipping.

---

## Quick Start: Reproducing Results

### 1. Environment Setup

```bash
# Create conda environment
conda create -y -n goaly python=3.12
conda activate goaly

# Install dependencies
cd stateful-dataloader
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
cd stateful-dataloader
huggingface-cli download TIGER-Lab/VisualWebInstruct --repo-type dataset --local-dir=./data
cd data
unzip images.zip
cd ..
```

### 3. Run Training

```bash
# Start fresh training
python multimodal_sft/train_v2.py

# Training will save checkpoints every 10 steps to ./checkpoints/
```

### 4. Test Checkpoint Resume

```bash
# 1. Start training, let it run until step 50+
python multimodal_sft/train_v2.py

# 2. Interrupt with Ctrl+C

# 3. Edit train_v2.py line 247:
#    resume_from_checkpoint = "./checkpoints/checkpoint-step-50"

# 4. Resume training
python multimodal_sft/train_v2.py
# Should print: "Resuming from dataloader state 200 / 905488"
# Training continues from exact position - no data skipped or duplicated
```

---

## Design Principles

### StatefulDataLoader Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    StatefulDataLoader                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────┐    ┌──────────────────────┐                   │
│  │ StatefulSampler │───→│ StatefulBatchSampler │                   │
│  │                 │    │                      │                   │
│  │ - index         │    │ - batch_size         │                   │
│  │ - length        │    │ - drop_last          │                   │
│  │ - shuffle       │    │                      │                   │
│  │ - perm (order)  │    │                      │                   │
│  └─────────────────┘    └──────────────────────┘                   │
│           │                                                         │
│           ▼                                                         │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    Checkpoint State                          │   │
│  │  - sampler.index (consumed position)                        │   │
│  │  - sampler.perm (shuffle order - for reproducibility)       │   │
│  │  - consumed_samples (actual processed count)                │   │
│  │                                                              │   │
│  │  Format: Apache Parquet (efficient, portable, schema-aware) │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### Key Design Decisions

#### 1. **Consumed vs Yielded Tracking**

With `num_workers > 0`, PyTorch prefetches batches ahead:
- **Yielded**: Indices sent to worker processes (ahead of actual processing)
- **Consumed**: Batches actually processed by training loop

```python
# Problem: Checkpoint saves yielded=100, but only consumed=84
# Resume skips samples 84-99!

# Solution: Track consumed separately, save consumed position
self._consumed_samples = 0  # Updated after each batch is processed
```

#### 2. **Parquet Serialization**

Using Apache Arrow/Parquet for checkpoint format because:
- Schema-aware: Type safety for complex nested structures
- Portable: Works across Python versions and platforms
- Efficient: Columnar format, compression support
- Extensible: Easy to add new fields without breaking old checkpoints

#### 3. **In-Place State Loading**

PyTorch's DataLoader doesn't allow replacing `batch_sampler` after construction. Solution:
```python
# Can't do: dataloader.batch_sampler = new_sampler
# Instead: Load state in-place into existing sampler
self.stateful_sampler.load_state_from_arrow(state)
```

#### 4. **Thread Safety**

Consumed counter uses threading.Lock for safety with multi-worker scenarios:
```python
with self._lock:
    self._consumed_samples += self._batch_size
```

---

## Integration into train_v2.py

### Changes from train.py

| Component | train.py | train_v2.py |
|-----------|----------|-------------|
| DataLoader | `torch.utils.data.DataLoader` | `StatefulDataLoader` |
| Checkpoint Save | Model + optimizer + scheduler | + `dataloader.parquet` |
| Checkpoint Load | Model + optimizer + scheduler | + dataloader state |
| Image Handling | Variable sizes | Fixed 448×448 |
| Memory | Basic | Aggressive cleanup |
| Workers | `num_workers=0` | `num_workers=8` |

### Key Integration Points

```python
# 1. Import StatefulDataLoader
from stateful_dataloader import StatefulDataLoader

# 2. Replace DataLoader
dataloader = StatefulDataLoader(
    dataset, batch_size=batch_size, shuffle=True,
    num_workers=8, pin_memory=True, prefetch_factor=2,
)

# 3. Save dataloader state with checkpoint
dataloader.save_ckpt(os.path.join(checkpoint_path, "dataloader.parquet"))

# 4. Load dataloader state on resume
dataloader.load_ckpt(dataloader_state_path)
```

---

## Optimizations Implemented

### 1. Memory Optimization

- **Gradient checkpointing**: Trades compute for memory
- **Aggressive cache clearing**: `clear_memory()` after each step
- **Fixed image size**: Enables proper batching (variable sizes caused OOM)

### 2. Speed Optimization

- **Multi-worker loading**: `num_workers=8` for parallel data loading
- **Pinned memory**: `pin_memory=True` for faster CPU→GPU transfer
- **Prefetching**: `prefetch_factor=2` keeps GPU fed

### 3. Robustness

- **Error handling**: Graceful fallback for corrupt/missing images
- **Token mismatch handling**: Skip batches that fail validation

---

## File Structure

```
multimodal_sft/
├── train.py              # Original training script (reference)
├── train_v2.py           # Modified with StatefulDataLoader
├── stateful_dataloader.py # StatefulDataLoader implementation
└── README.md             # Task description

checkpoints/
└── checkpoint-step-N/
    ├── model files...
    ├── optimizer.pt
    ├── scheduler.pt
    ├── training_state.pt
    └── dataloader.parquet  # NEW: DataLoader state
```

---

## Limitations & Assumptions

1. **Single-epoch design**: Shuffle permutation is generated once per epoch. Multi-epoch would need epoch-aware shuffling.

2. **Fixed image dimensions**: All images resized to 448×448 for batching compatibility. Higher quality possible with 896×896 but uses more VRAM.

3. **Approximate consumed tracking**: With multi-worker prefetching, there's inherent uncertainty of ±(num_workers × prefetch_factor × batch_size) samples.

4. **No distributed training**: Current implementation is single-GPU. Distributed would need additional synchronization.

---

## Testing Checkpoint Resume

```bash
# Verify exact resume:
# 1. Run training, note the sample indices being processed
# 2. Stop at step 50, checkpoint shows "consumed: 200"
# 3. Resume - first batch should be sample 200, not 0 or random

# The state_str() method shows:
# "200 consumed / 264 yielded / 905488 total"
#   ↑ actual position   ↑ prefetched ahead
```

---

## Future Improvements

1. **Distributed training support**: Shard sampler state across ranks
2. **Dynamic batching**: Group similar-length sequences for efficiency
3. **Multi-epoch shuffle**: Re-shuffle at epoch boundaries
4. **Gradient accumulation awareness**: Track at optimization step level
