"""
Stateful DataLoader for Resumable Training

This module provides a DataLoader implementation that can save and restore its
iteration state, enabling true checkpoint resumption without data duplication
or skipping.

Design Principles:
1. Track exact position in dataset (not just epoch number)
2. Preserve shuffle order for reproducibility
3. Handle multi-worker prefetching correctly (consumed vs yielded)
4. Use efficient, portable serialization (Apache Parquet)

Components:
- StatefulSampler: Tracks current index and shuffle permutation
- StatefulBatchSampler: Groups indices into batches
- StatefulDataLoader: Main interface with save/load checkpoint methods

Usage:
    dataloader = StatefulDataLoader(dataset, batch_size=4, shuffle=True)
    
    # Save checkpoint
    dataloader.save_ckpt("checkpoint.parquet")
    
    # Load checkpoint (resume)
    dataloader.load_ckpt("checkpoint.parquet")

Author: Leo Wang (@leobwang)
"""

from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.sampler import Sampler, BatchSampler
from typing import Optional, Sized, Iterator, List
import torch
import pyarrow as pa
import pyarrow.parquet as pq
import threading


class StatefulSampler(Sampler[int]):
    """
    A sampler that maintains its iteration state for checkpointing.
    
    This sampler tracks:
    - index: Current position in the dataset
    - length: Total number of samples
    - shuffle: Whether to shuffle indices
    - perm: The permutation tensor (shuffle order) for reproducibility
    
    The state can be serialized to/from Apache Arrow format for efficient
    checkpointing.
    
    Args:
        data_source: Dataset to sample from (used to get length)
        index: Starting index position (default: 0)
        length: Dataset length (alternative to data_source)
        shuffle: Whether to shuffle indices (default: False)
        perm: Pre-computed permutation tensor (for resume)
    
    Example:
        sampler = StatefulSampler(dataset, shuffle=True)
        for idx in sampler:
            # Process sample at idx
            pass
        # sampler.index now equals len(dataset)
    """
    
    # Apache Arrow schema for serialization
    # Using Arrow's struct type for nested data with type safety
    arrow_type = pa.struct([
        ("index", pa.int64()),      # Current position
        ("length", pa.int64()),     # Total samples
        ("shuffle", pa.bool_()),    # Shuffle enabled
        ("perm", pa.list_(pa.int64())),  # Shuffle permutation
    ])

    def __init__(
        self,
        data_source: Optional[Sized] = None,
        *,
        index: int = 0,
        length: Optional[int] = None,
        shuffle: bool = False,
        perm: Optional[torch.Tensor] = None,
    ):
        # Require either data_source or length to determine dataset size
        if data_source is None and length is None:
            raise ValueError("Provide either data_source or length")

        self.length: int = len(data_source) if data_source is not None else int(length)
        self.index: int = int(index)
        self.shuffle: bool = bool(shuffle)

        # Generate or restore shuffle permutation
        # Storing the full permutation ensures reproducibility on resume
        if self.shuffle:
            self.perm: Optional[torch.Tensor] = perm if perm is not None else torch.randperm(self.length)
        else:
            self.perm = perm

    def __iter__(self) -> Iterator[int]:
        """
        Iterate through dataset indices, starting from current position.
        
        The index is incremented as each value is yielded, so the state
        reflects "indices that have been dispatched" (not necessarily processed).
        """
        while self.index < self.length:
            current_index = self.index
            self.index += 1  # Advance before yielding
            
            if self.shuffle and self.perm is not None:
                # Apply shuffle permutation
                yield int(self.perm[current_index].item())
            else:
                # Sequential access
                yield int(current_index)

    def __len__(self) -> int:
        """Total number of samples in dataset."""
        return self.length

    @staticmethod
    def from_arrow(state: pa.Scalar) -> "StatefulSampler":
        """
        Reconstruct a StatefulSampler from Arrow serialized state.
        
        Used internally for checkpoint loading.
        """
        perm_scalar = state["perm"]
        perm = None
        if perm_scalar.is_valid:
            perm = torch.tensor(perm_scalar.as_py(), dtype=torch.int64)
        return StatefulSampler(
            data_source=None,
            length=int(state["length"].as_py()),
            index=int(state["index"].as_py()),
            shuffle=bool(state["shuffle"].as_py()),
            perm=perm,
        )

    def to_arrow(self) -> pa.Scalar:
        """
        Serialize sampler state to Apache Arrow format.
        
        Returns an Arrow Scalar containing all state needed to resume.
        """
        return pa.scalar(
            {
                "index": int(self.index),
                "length": int(self.length),
                "shuffle": bool(self.shuffle),
                "perm": self.perm.tolist() if self.perm is not None else None,
            },
            type=self.arrow_type,
        )

    def load_state_from_arrow(self, state: pa.Scalar):
        """
        Load state in-place from Arrow scalar.
        
        This modifies the existing sampler rather than creating a new one,
        which is necessary because PyTorch's DataLoader doesn't allow
        replacing the sampler after construction.
        
        Args:
            state: Arrow Scalar containing serialized sampler state
        """
        self.index = int(state["index"].as_py())
        self.length = int(state["length"].as_py())
        self.shuffle = bool(state["shuffle"].as_py())
        perm_scalar = state["perm"]
        if perm_scalar.is_valid:
            self.perm = torch.tensor(perm_scalar.as_py(), dtype=torch.int64)
        else:
            self.perm = None


class StatefulBatchSampler(BatchSampler):
    """
    A batch sampler that wraps StatefulSampler for batched iteration.
    
    Groups individual sample indices from StatefulSampler into batches.
    Supports checkpointing by delegating to the underlying StatefulSampler.
    
    Args:
        sampler: StatefulSampler instance to draw indices from
        batch_size: Number of samples per batch
        drop_last: Whether to drop incomplete final batch (default: False)
    """
    
    # Arrow schema for batch sampler state
    arrow_type = pa.struct([
        ("sampler", StatefulSampler.arrow_type),  # Nested sampler state
        ("batch_size", pa.int64()),
        ("drop_last", pa.bool_()),
    ])

    def __init__(self, sampler: StatefulSampler, batch_size: int, drop_last: bool = False):
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

    def __iter__(self) -> Iterator[List[int]]:
        """
        Yield batches of indices.
        
        Collects indices from the sampler until batch_size is reached,
        then yields the batch. Handles incomplete final batch based on
        drop_last setting.
        """
        batch: List[int] = []
        for idx in self.sampler:
            batch.append(int(idx))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        # Handle remaining samples
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        """Number of batches in one epoch."""
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size

    @staticmethod
    def from_arrow(state: pa.Scalar) -> "StatefulBatchSampler":
        """Reconstruct batch sampler from Arrow state."""
        return StatefulBatchSampler(
            sampler=StatefulSampler.from_arrow(state["sampler"]),
            batch_size=int(state["batch_size"].as_py()),
            drop_last=bool(state["drop_last"].as_py()),
        )

    def to_arrow(self) -> pa.Scalar:
        """Serialize batch sampler state to Arrow format."""
        return pa.scalar(
            {
                "sampler": self.sampler.to_arrow().as_py(),
                "batch_size": int(self.batch_size),
                "drop_last": bool(self.drop_last),
            },
            type=self.arrow_type,
        )

    def load_state_from_arrow(self, state: pa.Scalar):
        """Load state in-place from Arrow scalar."""
        self.sampler.load_state_from_arrow(state["sampler"])
        self.batch_size = int(state["batch_size"].as_py())
        self.drop_last = bool(state["drop_last"].as_py())


class StatefulDataLoader(DataLoader):
    """
    DataLoader with checkpoint support for resumable training.
    
    This extends PyTorch's DataLoader to track iteration state and support
    saving/loading checkpoints. Key features:
    
    1. **Exact Position Tracking**: Tracks which samples have been processed,
       not just yielded to worker processes.
    
    2. **Prefetch-Aware**: With num_workers > 0, workers prefetch batches
       ahead of the training loop. This class distinguishes between:
       - Yielded: Indices sent to workers (sampler.index)
       - Consumed: Batches actually processed by training (_consumed_samples)
       
       Checkpoints save the consumed count to avoid skipping samples on resume.
    
    3. **Reproducible Shuffling**: Saves the shuffle permutation so the same
       data order is maintained after resuming.
    
    Args:
        dataset: Dataset to load data from
        batch_size: Samples per batch (default: 1)
        shuffle: Randomize sample order (default: False)
        drop_last: Drop incomplete final batch (default: False)
        num_workers: Parallel data loading workers (default: 0)
        collate_fn: Function to merge samples into batch
        pin_memory: Use pinned memory for faster GPU transfer (default: False)
        prefetch_factor: Batches to prefetch per worker (default: None)
    
    Example:
        # Create dataloader
        dataloader = StatefulDataLoader(
            dataset, batch_size=4, shuffle=True,
            num_workers=4, pin_memory=True
        )
        
        # Training loop
        for batch in dataloader:
            loss = model(batch)
            loss.backward()
            
            # Save checkpoint
            if step % 100 == 0:
                dataloader.save_ckpt("dataloader.parquet")
        
        # Resume later
        dataloader.load_ckpt("dataloader.parquet")
        # Continues from exact position
    """
    
    # Parquet schema for checkpoint file
    ckpt_schema = pa.schema([
        ("sampler", StatefulSampler.arrow_type),
        ("batch_sampler", StatefulBatchSampler.arrow_type),
        ("consumed_samples", pa.int64()),  # Actual processed count
    ])

    def __init__(
        self,
        dataset: Dataset,
        *,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        num_workers: int = 0,
        collate_fn=None,
        pin_memory: bool = False,
        prefetch_factor: Optional[int] = None,
    ):
        # Create stateful sampler and batch sampler
        self.stateful_sampler = StatefulSampler(dataset, shuffle=shuffle)
        self.stateful_batch_sampler = StatefulBatchSampler(
            self.stateful_sampler, batch_size=batch_size, drop_last=drop_last
        )
        self._batch_size = batch_size
        
        # Track actually consumed samples (vs prefetched/yielded)
        # This is critical for correct checkpoint resume with num_workers > 0
        self._consumed_samples = 0
        self._lock = threading.Lock()  # Thread safety for multi-worker

        # Build kwargs for parent DataLoader
        kwargs = {
            "dataset": dataset,
            "batch_sampler": self.stateful_batch_sampler,
            "num_workers": num_workers,
            "collate_fn": collate_fn,
            "pin_memory": pin_memory,
        }
        # prefetch_factor only valid when using multiple workers
        if num_workers > 0 and prefetch_factor is not None:
            kwargs["prefetch_factor"] = prefetch_factor

        super().__init__(**kwargs)
    
    def __iter__(self):
        """
        Wrap parent iterator to track consumed batches.
        
        The consumed counter is updated AFTER yielding each batch,
        meaning it reflects batches that have been returned to the
        training loop (and presumably processed).
        """
        for batch in super().__iter__():
            yield batch
            # Update consumed count after batch is actually processed
            with self._lock:
                self._consumed_samples += self._batch_size

    def mark_batch_consumed(self, batch_size: Optional[int] = None):
        """
        Manually mark a batch as consumed.
        
        Alternative to auto-tracking for cases where you need precise control,
        such as when batches are processed asynchronously.
        
        Args:
            batch_size: Number of samples in batch (default: self._batch_size)
        """
        with self._lock:
            self._consumed_samples += batch_size or self._batch_size

    def load_ckpt(self, ckpt_path: str):
        """
        Load dataloader state from checkpoint file.
        
        Restores:
        - Sampler position (which samples to yield next)
        - Shuffle permutation (same data order as before interrupt)
        - Consumed samples count
        
        Args:
            ckpt_path: Path to checkpoint parquet file
        """
        table = pq.read_table(ckpt_path)
        sampler_state = table["sampler"][0]         # StructScalar
        batch_sampler_state = table["batch_sampler"][0]

        # Load state in-place to avoid PyTorch's restriction on setting batch_sampler
        # (PyTorch doesn't allow: dataloader.batch_sampler = new_sampler)
        self.stateful_sampler.load_state_from_arrow(sampler_state)
        self.stateful_batch_sampler.load_state_from_arrow(batch_sampler_state)
        
        # Load consumed samples if available (backward compatible with old checkpoints)
        if "consumed_samples" in table.column_names:
            self._consumed_samples = int(table["consumed_samples"][0].as_py())
        else:
            # Fallback for old checkpoints without consumed tracking
            self._consumed_samples = self.stateful_sampler.index

    def save_ckpt(self, ckpt_path: str):
        """
        Save dataloader state to checkpoint file.
        
        IMPORTANT: Saves the CONSUMED count, not the YIELDED count.
        
        With num_workers > 0, the sampler yields indices to worker processes
        ahead of the training loop's consumption. If we saved the yielded
        count, resuming would skip the prefetched-but-unprocessed samples.
        
        By saving consumed count, we ensure resume starts from the exact
        sample where training actually left off.
        
        Args:
            ckpt_path: Path to save checkpoint parquet file
        """
        with self._lock:
            consumed = self._consumed_samples
        
        # Create a temporary sampler state with consumed index
        # This overrides the yielded index with the actual consumed position
        sampler_state = self.stateful_sampler.to_arrow().as_py()
        sampler_state["index"] = consumed  # Override with consumed count
        
        row = {
            "sampler": sampler_state,
            "batch_sampler": self.stateful_batch_sampler.to_arrow().as_py(),
            "consumed_samples": consumed,
        }
        # Update batch_sampler's sampler index too for consistency
        row["batch_sampler"]["sampler"]["index"] = consumed
        
        table = pa.Table.from_pylist([row], schema=self.ckpt_schema)
        pq.write_table(table, ckpt_path)
        
    def get_state(self) -> dict:
        """
        Get current dataloader state as dictionary.
        
        Useful for logging or debugging. Returns both consumed and yielded
        counts to show the prefetch gap.
        
        Returns:
            Dictionary with sampler state, consumed count, and yielded count
        """
        with self._lock:
            consumed = self._consumed_samples
        return {
            "sampler": self.stateful_sampler.to_arrow().as_py(),
            "batch_sampler": self.stateful_batch_sampler.to_arrow().as_py(),
            "consumed_samples": consumed,
            "yielded_samples": self.stateful_sampler.index,
        }
        
    def state_str(self) -> str:
        """
        Human-readable state string for logging.
        
        Shows consumed/yielded/total when they differ, or just consumed/total
        when they're the same (e.g., num_workers=0).
        
        Returns:
            String like "200 consumed / 264 yielded / 905488 total"
        """
        with self._lock:
            consumed = self._consumed_samples
        yielded = self.stateful_sampler.index
        total = self.stateful_sampler.length
        if consumed != yielded:
            return f"{consumed} consumed / {yielded} yielded / {total} total"
        return f"{consumed} / {total}"
