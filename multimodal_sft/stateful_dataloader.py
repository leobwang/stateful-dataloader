from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from torch.utils.data.sampler import Sampler, BatchSampler
from typing import Optional, Sized, Iterator, List
import torch
import pyarrow as pa
import pyarrow.parquet as pq


class StatefulSampler(Sampler[int]):
    arrow_type = pa.struct([
        ("index", pa.int64()),
        ("length", pa.int64()),
        ("shuffle", pa.bool_()),
        ("perm", pa.list_(pa.int64())),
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
        if data_source is None and length is None:
            raise ValueError("Provide either data_source or length")

        self.length: int = len(data_source) if data_source is not None else int(length)
        self.index: int = int(index)
        self.shuffle: bool = bool(shuffle)

        if self.shuffle:
            self.perm: Optional[torch.Tensor] = perm if perm is not None else torch.randperm(self.length)
        else:
            self.perm = perm

    def __iter__(self) -> Iterator[int]:
        while self.index < self.length:
            if self.shuffle and self.perm is not None:
                yield int(self.perm[self.index].item())
            else:
                yield int(self.index)
            self.index += 1

    def __len__(self) -> int:
        return self.length

    @staticmethod
    def from_arrow(state: pa.Scalar) -> "StatefulSampler":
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
        return pa.scalar(
            {
                "index": int(self.index),
                "length": int(self.length),
                "shuffle": bool(self.shuffle),
                "perm": self.perm.tolist() if self.perm is not None else None,
            },
            type=self.arrow_type,
        )


class StatefulBatchSampler(BatchSampler):
    arrow_type = pa.struct([
        ("sampler", StatefulSampler.arrow_type),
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
        batch: List[int] = []
        for idx in self.sampler:
            batch.append(int(idx))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size

    @staticmethod
    def from_arrow(state: pa.Scalar) -> "StatefulBatchSampler":
        return StatefulBatchSampler(
            sampler=StatefulSampler.from_arrow(state["sampler"]),
            batch_size=int(state["batch_size"].as_py()),
            drop_last=bool(state["drop_last"].as_py()),
        )

    def to_arrow(self) -> pa.Scalar:
        return pa.scalar(
            {
                "sampler": self.sampler.to_arrow().as_py(),
                "batch_size": int(self.batch_size),
                "drop_last": bool(self.drop_last),
            },
            type=self.arrow_type,
        )


class StatefulDataLoader(DataLoader):
    ckpt_schema = pa.schema([
        ("sampler", StatefulSampler.arrow_type),
        ("batch_sampler", StatefulBatchSampler.arrow_type),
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
    ):
        self.stateful_sampler = StatefulSampler(dataset, shuffle=shuffle)
        self.stateful_batch_sampler = StatefulBatchSampler(
            self.stateful_sampler, batch_size=batch_size, drop_last=drop_last
        )

        super().__init__(
            dataset,
            batch_sampler=self.stateful_batch_sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )

    def load_ckpt(self, ckpt_path: str):
        table = pq.read_table(ckpt_path)
        sampler_state = table["sampler"][0]         # StructScalar
        batch_sampler_state = table["batch_sampler"][0]

        self.stateful_sampler = StatefulSampler.from_arrow(sampler_state)
        self.stateful_batch_sampler = StatefulBatchSampler.from_arrow(batch_sampler_state)

        self.batch_sampler = self.stateful_batch_sampler

    def save_ckpt(self, ckpt_path: str):
        row = {
            "sampler": self.stateful_sampler.to_arrow().as_py(),
            "batch_sampler": self.stateful_batch_sampler.to_arrow().as_py(),
        }
        table = pa.Table.from_pylist([row], schema=self.ckpt_schema)
        pq.write_table(table, ckpt_path)
