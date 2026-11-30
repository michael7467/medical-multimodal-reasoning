from tqdm import tqdm

from medical_multimodal_reasoning.config import (
    CLASSES,
    DATA_DIR,
    EXTERNAL_SPLIT,
    HF_DATASET,
    SOURCE_SPLIT,
)


def bucket_for(index: int, buckets: list[tuple[str, int]]) -> str:
    limit = 0
    for name, size in buckets:
        limit += size
        if index < limit:
            return name
    raise IndexError(index)


def collect(hf_split: str, buckets: list[tuple[str, int]], seed: int, buffer_size: int = 2000) -> list[int]:
    from datasets import load_dataset

    target = sum(size for _, size in buckets)
    counts = [0] * len(CLASSES)
    stream = load_dataset(HF_DATASET, split=hf_split, streaming=True).shuffle(seed=seed, buffer_size=buffer_size)
    with tqdm(total=target * len(CLASSES), desc=hf_split) as bar:
        for row in stream:
            label = int(row["label"])
            index = counts[label]
            if index >= target:
                continue
            folder = DATA_DIR / bucket_for(index, buckets) / CLASSES[label]
            folder.mkdir(parents=True, exist_ok=True)
            row["image"].convert("RGB").save(folder / f"{hf_split}_{index:05d}.png")
            counts[label] += 1
            bar.update(1)
            if min(counts) >= target:
                break
    return counts


def prepare(n_train: int, n_test: int, n_external: int, seed: int) -> dict[str, list[int]]:
    return {
        SOURCE_SPLIT: collect(SOURCE_SPLIT, [("train", n_train), ("test", n_test)], seed),
        EXTERNAL_SPLIT: collect(EXTERNAL_SPLIT, [("external", n_external)], seed),
    }
