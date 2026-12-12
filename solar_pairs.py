"""Frame-aligned proxy and RGB pairs in the SolarRenderer WebDataset layout."""

import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import av
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from proxy_types import validate_proxy_type


def clean_prompt(value):
    text = str(value or "").strip()
    match = re.search(r"(?im)^\s*(?:summary|caption|description)\s*:", text)
    if match and "subject_definitions" in text[:match.start()].lower():
        text = text[match.end():].strip()
    text = re.sub(r"(?i)[<\[]\s*(?:video|image|shot)\s*\d+\s*[>\]]", "the scene", text)
    text = re.sub(r"\[(?:keyframe completion|reference guided)\]", "", text, flags=re.I)
    return " ".join(text.split())


def segment_ranges(num_frames, segments):
    if not 1 <= segments <= num_frames:
        raise ValueError("The number of segments must be between 1 and the number of frames")
    # Round equal-time boundaries to the nearest frame, without gaps or overlaps.
    boundaries = [(i * num_frames + segments // 2) // segments for i in range(segments + 1)]
    return tuple(zip(boundaries[:-1], boundaries[1:]))


def curriculum_records(records, short_source_pairs, split_seed, stage):
    if not 0 < short_source_pairs < len(records):
        raise ValueError("The short and full stages must both have source videos")
    keys = {record[1] for record in records}
    if len(keys) != len(records):
        raise ValueError("Curriculum splitting needs unique original video IDs across shards")

    def partition_order(record):
        key = record[1]
        return hashlib.sha256(f"{split_seed}:{key}".encode("utf-8")).digest(), key

    ordered = sorted(records, key=partition_order)
    if stage == "short":
        return ordered[:short_source_pairs]
    if stage == "full":
        return ordered[short_source_pairs:]
    raise ValueError(f"Unknown curriculum stage: {stage}")


def fit_frame(image, size, resampling, require_native_size, source):
    if image.size == size:
        return image.convert("RGB")
    if require_native_size:
        raise ValueError(f"{source}: native size {image.width}×{image.height}, expected {size[0]}×{size[1]}")
    return ImageOps.fit(image.convert("RGB"), size, resampling)


def read_clip(source, num_frames, size, fps, *, require_full_clip=False, frame_range=None,
              proxy_type=None, require_native_size=False):
    start, end = frame_range if frame_range is not None else (0, num_frames)
    if not 0 <= start < end <= num_frames:
        raise ValueError(f"Invalid frame range [{start}, {end}) for {num_frames} source frames")
    read_to_end = require_full_clip and end == num_frames
    resampling = Image.Resampling.NEAREST if proxy_type == "semantic" else Image.Resampling.BICUBIC
    with av.open(source) as container:
        stream = container.streams.video[0]
        if not stream.average_rate or abs(float(stream.average_rate) - fps) > 0.05:
            raise ValueError(f"Expected {fps} FPS, got {stream.average_rate}")
        frames, stamps = [], []
        decoded = 0
        for index, frame in enumerate(container.decode(stream)):
            decoded = index + 1
            if index >= num_frames:
                break
            if index >= start:
                frames.append(fit_frame(frame.to_image(), size, resampling, require_native_size, source))
                stamps.append(frame.time)
            if not read_to_end and decoded == end:
                break
    if read_to_end and decoded != num_frames:
        raise ValueError(f"Expected exactly {num_frames} decoded frames, got {decoded}")
    if len(frames) != end - start:
        raise ValueError(f"Expected {end - start} frames in [{start}, {end}), got {len(frames)}")
    return frames, stamps


def read_ref(source, size, *, require_native_size=False):
    with Image.open(source) as image:
        return fit_frame(image, size, Image.Resampling.BICUBIC, require_native_size, source)


def paired_entries(members):
    for entry in members.values():
        if entry.name.endswith(".json"):
            key = entry.name[:-5]
            required = ("condition.mp4", "render.mp4", "first_frame.png")
            if all(f"{key}.{suffix}" in members for suffix in required):
                yield key, entry


class SolarPairs(Dataset):
    def __init__(
        self, root, selected, frames, width, height, fps, *, require_full_clip=False, segments=1, prompts=None,
        typed_proxies=False, default_proxy_type=None, require_native_size=False, use_text_conditioning=True,
    ):
        self.root = Path(root)
        self.frames = frames
        self.frame_ranges = segment_ranges(frames, segments)
        self.size = (width, height)
        self.fps = fps
        self.require_full_clip = require_full_clip
        self.require_native_size = require_native_size
        if default_proxy_type is not None:
            validate_proxy_type(default_proxy_type)
        self.records = []
        self.members = {}
        for name in json.loads(Path(selected).read_text()):
            shard = self.root / name
            if not shard.is_file():
                if self.require_full_clip:
                    raise FileNotFoundError(shard)
                continue
            with tarfile.open(shard, "r:") as archive:
                members = {entry.name: entry for entry in archive if entry.isfile()}
                for key, entry in paired_entries(members):
                    if (use_text_conditioning and prompts is None) or typed_proxies:
                        with archive.extractfile(entry) as contents:
                            metadata = json.load(contents)
                    proxy_type = default_proxy_type
                    if typed_proxies:
                        proxy_type = validate_proxy_type(metadata.get("proxy_type", default_proxy_type or "graybox"))
                    if not use_text_conditioning:
                        prompt = None
                    elif prompts is None:
                        prompt = clean_prompt(metadata.get("prompt"))
                    else:
                        if key not in prompts:
                            raise ValueError(f"Missing rewritten prompt for {key} in {shard.name}")
                        prompt = prompts[key]
                    if prompt or not use_text_conditioning:
                        self.records.append((shard, key, prompt, proxy_type))
            self.members[shard] = members
        if not self.records:
            raise ValueError("No complete proxy and RGB pairs in the selected shards")

    def __len__(self):
        return len(self.records) * len(self.frame_ranges)

    def __getitem__(self, index):
        record_index, segment = divmod(index, len(self.frame_ranges))
        shard, key, prompt, proxy_type = self.records[record_index]
        start, end = self.frame_ranges[segment]
        with shard.open("rb") as archive:
            def member(suffix):
                info = self.members[shard][f"{key}.{suffix}"]
                archive.seek(info.offset_data)
                return io.BytesIO(archive.read(info.size))

            proxy, proxy_time = read_clip(
                member("condition.mp4"), self.frames, self.size, self.fps,
                require_full_clip=self.require_full_clip, frame_range=(start, end), proxy_type=proxy_type,
                require_native_size=self.require_native_size,
            )
            target, target_time = read_clip(
                member("render.mp4"), self.frames, self.size, self.fps,
                require_full_clip=self.require_full_clip, frame_range=(start, end),
                require_native_size=self.require_native_size,
            )
            ref = (read_ref(member("first_frame.png"), self.size, require_native_size=self.require_native_size)
                   if start == 0 else target[0])
        sample_id = f"{key}[{start}:{end}]" if len(self.frame_ranges) > 1 else key
        if any(t is None or u is None or abs(t-u) > 0.5/self.fps for t, u in zip(proxy_time, target_time)):
            raise ValueError(f"Video timestamps do not align for {sample_id}")
        sample = {"id": sample_id, "proxy": proxy, "target": target, "reference": ref}
        if prompt is not None:
            sample["prompt"] = prompt
        if proxy_type is not None:
            sample["proxy_type"] = proxy_type
        return sample
