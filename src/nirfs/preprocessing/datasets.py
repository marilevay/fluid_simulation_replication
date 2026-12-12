"""Training datasets: SDF samples per frame, and segments of consecutive frames for the joint training.

NIRFS decodes "frames uniformly down-sampled from each segment" so as "to fit more segments in one batch" (Sec. 4.2),
without a rate. Not specified in NIRFS: the segment is cut into DECODE_INTERVALS equal steps, so the decoder sees the
same number of frames per segment (9) at every segment length.
"""
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch as tc
from torch.utils.data import Dataset


class SDFDataset(Dataset):
    """SDF samples of every frame of the given simulations, as written by SampleProcessor, one item per frame."""

    def __init__(self, processed_dir, n_points, sim_ids = ["mesh"], seed_value=42):
        """
        Inputs:
            processed_dir (str): directory of the processed data
            n_points (int): SDF points drawn per frame and item
            sim_ids (list): simulation IDs to include
            seed_value (int): seed of numpy's global random state
        """
        np.random.seed(seed_value)
        self.n_points = n_points
        self.files, self.frame_index = self.build_index(processed_dir, sim_ids)

    def build_index(self, processed_dir, simulation_ids):
        """Index the frame files of each simulation with their w_geometry from the metadata.

        Outputs:
            files (list of dict): one entry per frame, all simulations in order
            frame_index (list of list): per simulation, the indices of its frames in files
        """
        files, frame_index = [], []
        for sim_id in simulation_ids:
            points = sorted(Path(processed_dir).glob(f"{sim_id}_*_sampled_points.npy"))
            if not points:
                raise FileNotFoundError(f"No processed data found for simulation ID '{sim_id}' in directory '{processed_dir}'. Please run SampleProcessor to generate the data.")
            frame_nums = [int(re.search(r"(\d+)_sampled_points", p.stem).group(1)) for p in points]
            assert frame_nums == list(range(frame_nums[0], frame_nums[0] + len(frame_nums))), "Frame numbers are not consecutive."

            # per-frame geometry weights from the simulation metadata, by frame number
            with open(Path(processed_dir) / f"{sim_id}_metadata.json", "r") as f:
                frames_metadata = json.load(f)["frames"]
            w_geometry = dict(zip(frames_metadata["frame"], frames_metadata["w_geometry"]))
            missing = [p for p in points if not p.with_name(p.name.replace('_sampled_points.npy', '_signed_distances.npy')).exists()]
            assert not missing, f"{len(missing)} Frames of {sim_id} have no signed distances file"

            simulation_frames = []
            for p, frame_num in zip(points, frame_nums):
                files.append({
                    'points_file': str(p),
                    'distances_file': str(p.with_name(p.name.replace('_sampled_points.npy', '_signed_distances.npy'))),
                    'frame_num': frame_num,
                    'simulation_id': sim_id, 
                    'w_geometry': w_geometry[frame_num]
                })
                simulation_frames.append(len(files) - 1)
            frame_index.append(simulation_frames)

        return files, frame_index
    
    def __getitem__(self, idx, n=10):
        """n_points samples of frame idx, drawn without replacement with probability proportional to
        w_point = (|SDF| + 1)^-n, n = 10, which favours points near the surface (as in NIRFS for binary collisions).

        Outputs:
            x (tc.Tensor): points, (n_points, 3)
            sdf (tc.Tensor): signed distances, (n_points,)
            w_geometry (tc.Tensor): geometry weight of the frame, scalar
        """
        file_info = self.files[idx]
        sampled_points = np.load(file_info['points_file'])
        sdf_values = np.load(file_info['distances_file'])
        w_points = (np.abs(sdf_values) + 1) ** -n
        idx = np.random.choice(len(sdf_values), self.n_points, replace=False, p = w_points / np.sum(w_points))
        
        return tc.from_numpy(sampled_points[idx]), tc.from_numpy(sdf_values[idx]), tc.tensor(file_info['w_geometry'],  dtype=tc.float32)
    
    def __len__(self):
        return len(self.files)


# equal steps a segment is cut into for the decoded frames (see the module docstring)
DECODE_INTERVALS = 8


def decoded_offsets(seg_len):
    """Offsets of the decoded frames in a segment of seg_len + 1 frames: every seg_len // DECODE_INTERVALS-th frame (at
    least every frame), plus the last one so the segment's end is always decoded. The stride doubles as the segment
    length doubles (8: every frame, 16: every 2nd, 128: every 16th), and no frame is decoded twice."""
    stride = max(1, seg_len // DECODE_INTERVALS)
    offsets = list(range(0, seg_len + 1, stride))
    if offsets[-1] != seg_len:
        offsets.append(seg_len)
    return tc.tensor(offsets)


class SegmentDataset(Dataset):
    """Random segments of seg_len + 1 consecutive frames of one simulation for L_ODE, each with len(decoded_offsets)
    frames of the same simulation decoded for L_SDF. An epoch has enough segments to decode as many frames as the
    training set has (Sec. 4.2); with the same number of decoded frames per segment, this is the same at every seg_len
    the trainer sets.

    sdf_frames chooses the decoded frames: "segment" down-samples the segment itself as in NIRFS (Sec. 4.2, see
    decoded_offsets), which decodes the first and last frames less often, since few segments contain them;
    "whole_simulation" (different from NIRFS) draws them at random from the whole simulation, so every frame is
    decoded equally often."""
    def __init__(self, sdf_dataset, seg_len, batch_size, sdf_frames="segment"):
        if sdf_frames not in ("segment", "whole_simulation"):
            raise ValueError(f"sdf_frames must be 'segment' or 'whole_simulation', not {sdf_frames!r}")
        self.sdf_dataset = sdf_dataset
        self.frame_index = sdf_dataset.frame_index
        self.seg_len = seg_len
        self.batch_size = batch_size
        self.sdf_frames = sdf_frames
        self.n_training_frames = sum(len(frames) for frames in self.frame_index)

    def batches_per_epoch(self, seg_len=None):
        """Batches that decode about n_training_frames frames at segment length seg_len (default: the current one)."""
        decoded = len(decoded_offsets(self.seg_len if seg_len is None else seg_len))
        return max(1, math.ceil(self.n_training_frames / (self.batch_size * decoded)))

    def __getitem__(self, _):
        simulation_index = random.randrange(len(self.frame_index))
        start_frame = random.randrange(len(self.frame_index[simulation_index]) - self.seg_len)
        frames = tc.arange(start_frame, start_frame + self.seg_len + 1)
        if self.sdf_frames == "whole_simulation":
            n_decoded = len(decoded_offsets(self.seg_len))
            decoded_frames = tc.tensor(sorted(random.sample(range(len(self.frame_index[simulation_index])), n_decoded)))
        else:
            decoded_frames = frames[decoded_offsets(self.seg_len)]
        x, sdf, w = zip(*(self.sdf_dataset[self.frame_index[simulation_index][f]] for f in decoded_frames.tolist()))
        return {"simulation index": simulation_index, "frames": frames, "decoded_frames": decoded_frames,
                "x": tc.stack(x), "sdf": tc.stack(sdf), "w_geometry": tc.stack(w)}

    def __len__(self):
        return self.batches_per_epoch() * self.batch_size
