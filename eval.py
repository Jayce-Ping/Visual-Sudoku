"""Standalone Sudoku Evaluator for batch evaluation."""

import json
import copy
import re
from pathlib import Path
from typing import Optional, Union
from dataclasses import dataclass, field
from PIL import Image, ImageOps
from tqdm import tqdm
import numpy as np


@dataclass
class EvalResult:
    """Single evaluation result."""
    idx: str
    sol_id: str
    puzzle_file: str
    video_file: str
    reward: float
    clue_count: int
    puzzle_ocr: str
    solution_ocr: str
    status: str = "success"
    error: Optional[str] = None


@dataclass
class GroupStats:
    """Statistics for a group of results by clue_count."""
    clue_count: int
    total: int
    accuracy: float
    mean_reward: float
    std_reward: float


@dataclass
class EvalSummary:
    """Evaluation summary with statistics."""
    total: int
    success: int
    failed: int
    accuracy: float
    mean_reward: float
    std_reward: float
    min_reward: float
    max_reward: float
    group_stats: list[GroupStats] = field(default_factory=list)
    results: list[EvalResult] = field(default_factory=list)


class SudokuEvaluator:
    """
    Standalone Sudoku solution evaluator using OCR.
    
    Supports backends: 'paddle', 'got', 'vllm'.
    When images_dir is None, extracts puzzle from video's first frame.
    """
    
    VIDEO_PATTERN = re.compile(r"^(.+)_sol(\d+)(?:_gen)?$")
    
    # vLLM constants
    VLLM_CELL_SIZE = 256
    VLLM_PADDING_RATIO = 0.1
    VLLM_PROMPT = "Identify the digit in this image. Output ONLY a single digit (1-9). If the cell is empty or has no digit, output 0."
    
    def __init__(
        self,
        ocr_backend: str = "paddle",
        device: Optional[str] = None,
        batch_size: int = 8,
        vllm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        vllm_tp_size: int = 1,
        vllm_gmu: float = 0.9,
    ):
        """
        Args:
            ocr_backend: OCR backend ('paddle', 'got', or 'vllm').
            device: Computation device (e.g., 'cuda:0').
            batch_size: Batch size for GOT-OCR processing.
            vllm_model: Model path/name for vLLM backend.
            vllm_tp_size: Tensor parallel size for vLLM.
            vllm_gmu: GPU memory utilization for vLLM.
        """
        self.ocr_backend = ocr_backend
        self.batch_size = batch_size
        self.device = device or ("cuda:0" if self._cuda_available() else "cpu")
        self.vllm_model = vllm_model
        self.vllm_tp_size = vllm_tp_size
        self.vllm_gmu = vllm_gmu

        if ocr_backend == "got":
            self._init_got_ocr()
        elif ocr_backend == "vllm":
            self._init_vllm_ocr()
        else:
            self._init_paddle_ocr()
    
    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def _init_got_ocr(self):
        """Initialize GOT-OCR model."""
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText
        
        self.model = AutoModelForImageTextToText.from_pretrained(
            "stepfun-ai/GOT-OCR-2.0-hf",
            device_map=self.device,
            torch_dtype=torch.bfloat16,
        )
        self.processor = AutoProcessor.from_pretrained(
            "stepfun-ai/GOT-OCR-2.0-hf", use_fast=True
        )
    
    def _init_paddle_ocr(self):
        """Initialize PaddleOCR with proper device handling."""
        import os
        from paddleocr import PaddleOCR
        
        old_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        
        if "cuda" in self.device:
            gpu_id = self.device.split(":")[-1] if ":" in self.device else "0"
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
            use_gpu = True
        else:
            use_gpu = False
        
        try:
            self.ocr = PaddleOCR(
                use_gpu=use_gpu,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                use_angle_cls=False,
                show_log=False,
            )
        finally:
            if old_cuda_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_cuda_visible

    def _init_vllm_ocr(self):
        """Initialize vLLM with Qwen-VL for OCR."""
        import os
        os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams
        
        self.vllm_processor = AutoProcessor.from_pretrained(self.vllm_model)
        self.vllm_llm = LLM(
            model=self.vllm_model,
            tensor_parallel_size=self.vllm_tp_size,
            seed=42,
            gpu_memory_utilization=self.vllm_gmu,
            max_model_len=512,
            trust_remote_code=True,
            limit_mm_per_prompt={"image": 1},
        )
        self.vllm_sampling_params = SamplingParams(
            temperature=0,
            max_tokens=5,
            top_k=-1,
        )

    # ==================== Image/Video Loading ====================
    
    def _split_grid(self, img: Image.Image) -> list[Image.Image]:
        """Split 9x9 sudoku image into 81 cell images."""
        w, h = img.size
        cw, ch = w // 9, h // 9
        return [
            img.crop((j * cw, i * ch, (j + 1) * cw, (i + 1) * ch))
            for i in range(9) for j in range(9)
        ]
    
    def _split_grid_vllm(self, img: Image.Image) -> list[Image.Image]:
        """Split grid with padding and resize for vLLM backend."""
        w, h = img.size
        step_w, step_h = w / 9, h / 9
        pad_w, pad_h = step_w * self.VLLM_PADDING_RATIO, step_h * self.VLLM_PADDING_RATIO
        
        crops = []
        for row in range(9):
            for col in range(9):
                left = col * step_w + pad_w
                top = row * step_h + pad_h
                right = (col + 1) * step_w - pad_w
                bottom = (row + 1) * step_h - pad_h
                
                cell = img.crop((left, top, right, bottom))
                cell = ImageOps.expand(cell, border=10, fill=(255, 255, 255))
                cell = cell.resize(
                    (self.VLLM_CELL_SIZE, self.VLLM_CELL_SIZE),
                    Image.Resampling.BICUBIC
                )
                crops.append(cell)
        return crops
    
    @staticmethod
    def load_video_first_frame(path: Union[str, Path]) -> Image.Image:
        """Load the first frame from video file."""
        import cv2
        
        cap = cv2.VideoCapture(str(path))
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError(f"Failed to read first frame from {path}")
        
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    @staticmethod
    def load_video_last_frame(path: Union[str, Path]) -> Image.Image:
        """Load the last frame from video file."""
        import cv2
        
        cap = cv2.VideoCapture(str(path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            raise ValueError(f"Failed to read last frame from {path}")
        
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    @staticmethod
    def load_video_frames(path: Union[str, Path]) -> tuple[Image.Image, Image.Image]:
        """Load first and last frames from video file efficiently."""
        import cv2
        
        cap = cv2.VideoCapture(str(path))
        
        # Read first frame
        ret, first_frame = cap.read()
        if not ret:
            cap.release()
            raise ValueError(f"Failed to read first frame from {path}")
        
        # Seek to last frame
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
            ret, last_frame = cap.read()
            if not ret:
                last_frame = first_frame  # Fallback
        else:
            last_frame = first_frame
        
        cap.release()
        
        return (
            Image.fromarray(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)),
            Image.fromarray(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)),
        )

    # ==================== OCR Methods ====================
    
    def _ocr_grids_got(self, images: list[Image.Image]) -> list[str]:
        """OCR using GOT-OCR model."""
        import torch
        
        if not images:
            return []
        
        all_cells = [cell for img in images for cell in self._split_grid(img)]
        all_digits = []
        
        with torch.no_grad():
            for i in range(0, len(all_cells), self.batch_size):
                batch = all_cells[i:i + self.batch_size]
                inputs = self.processor(batch, return_tensors="pt").to(self.device)
                generate_ids = self.model.generate(
                    **inputs,
                    do_sample=False,
                    tokenizer=self.processor.tokenizer,
                    stop_strings="<|im_end|>",
                    max_new_tokens=1,
                )
                texts = self.processor.batch_decode(
                    generate_ids[:, inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                all_digits.extend(next((c for c in t if c.isdigit()), '0') for t in texts)
        
        return [''.join(all_digits[i * 81:(i + 1) * 81]) for i in range(len(images))]
    
    def _ocr_grids_paddle(self, images: list[Image.Image]) -> list[str]:
        """OCR using PaddleOCR - process full grid and map by coordinates."""
        if not images:
            return []
        
        results = []
        for img in images:
            w, h = img.size
            cw, ch = w / 9, h / 9
            img_np = np.array(img.convert("RGB"))
            
            ocr_result = self.ocr.ocr(img_np, cls=False)
            grid = [['0'] * 9 for _ in range(9)]
            
            if ocr_result and ocr_result[0]:
                for item in ocr_result[0]:
                    box, (text, _) = item[0], item[1]
                    cx = sum(p[0] for p in box) / 4
                    cy = sum(p[1] for p in box) / 4
                    col, row = int(cx // cw), int(cy // ch)
                    if 0 <= row < 9 and 0 <= col < 9:
                        digit = next((c for c in text if c.isdigit()), None)
                        if digit and grid[row][col] == '0':
                            grid[row][col] = digit
            
            results.append(''.join(''.join(row) for row in grid))
        return results
    
    def _ocr_grids_vllm(self, images: list[Image.Image]) -> list[str]:
        """OCR using vLLM with Qwen-VL model."""
        from qwen_vl_utils import process_vision_info
        
        if not images:
            return []
        
        all_inputs = []
        img_indices = []
        
        for img_idx, img in enumerate(images):
            cells = self._split_grid_vllm(img)
            for cell in cells:
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": cell},
                        {"type": "text", "text": self.VLLM_PROMPT},
                    ],
                }]
                
                text = self.vllm_processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs, video_kwargs = process_vision_info(
                    messages,
                    image_patch_size=self.vllm_processor.image_processor.patch_size,
                    return_video_kwargs=True,
                    return_video_metadata=True,
                )
                
                mm_data = {}
                if image_inputs is not None:
                    mm_data['image'] = image_inputs
                if video_inputs is not None:
                    mm_data['video'] = video_inputs
                
                all_inputs.append({
                    'prompt': text,
                    'multi_modal_data': mm_data,
                    'mm_processor_kwargs': video_kwargs,
                })
                img_indices.append(img_idx)
        
        outputs = self.vllm_llm.generate(all_inputs, self.vllm_sampling_params)
        
        grids = [['0'] * 81 for _ in range(len(images))]
        for i, output in enumerate(outputs):
            text = output.outputs[0].text.strip()
            match = re.search(r'[0-9]', text)
            digit = match.group(0) if match else '0'
            
            img_idx = img_indices[i]
            cell_idx = sum(1 for j in range(i) if img_indices[j] == img_idx)
            if cell_idx < 81:
                grids[img_idx][cell_idx] = digit
        
        return [''.join(g) for g in grids]
    
    def ocr_grid(self, images: list[Image.Image]) -> list[str]:
        """OCR dispatcher based on backend."""
        if self.ocr_backend == "got":
            return self._ocr_grids_got(images)
        elif self.ocr_backend == "vllm":
            return self._ocr_grids_vllm(images)
        return self._ocr_grids_paddle(images)

    # ==================== Reward Computation ====================
    
    @staticmethod
    def _to_grid(digits: str) -> list[list[int]]:
        """Convert 81-char string to 9x9 grid."""
        return [[int(digits[i * 9 + j]) for j in range(9)] for i in range(9)]
    
    @staticmethod
    def _is_valid_placement(grid: list[list[int]], row: int, col: int, num: int) -> bool:
        """Check if placing num at (row, col) violates Sudoku rules."""
        if num == 0:
            return True
        if num in grid[row] or num in [grid[i][col] for i in range(9)]:
            return False
        br, bc = 3 * (row // 3), 3 * (col // 3)
        return all(
            grid[br + i][bc + j] != num
            for i in range(3) for j in range(3)
            if (br + i, bc + j) != (row, col)
        )
    
    def compute_reward(self, puzzle_str: str, solution_str: str) -> float:
        """Compute reward as ratio of correctly filled cells."""
        puzzle_grid = self._to_grid(puzzle_str)
        working_grid = copy.deepcopy(puzzle_grid)
        
        correct, total = 0, 0
        
        for idx in range(81):
            row, col = divmod(idx, 9)
            p, s = puzzle_str[idx], solution_str[idx]
            
            if p != '0' or s == '0':
                continue
            
            total += 1
            if self._is_valid_placement(working_grid, row, col, int(s)):
                working_grid[row][col] = int(s)
                correct += 1
        
        return correct / total if total > 0 else 0.0

    # ==================== Evaluation Interface ====================
    
    def evaluate_single(
        self,
        puzzle: Image.Image,
        solution: Image.Image,
    ) -> tuple[float, int, str, str]:
        """Evaluate a single puzzle-solution pair."""
        puzzle_text = self.ocr_grid([puzzle])[0]
        solution_text = self.ocr_grid([solution])[0]
        clue_count = sum(1 for c in puzzle_text if c != '0')
        reward = self.compute_reward(puzzle_text, solution_text)
        return reward, clue_count, puzzle_text, solution_text
    
    def evaluate(
        self,
        videos_dir: Union[str, Path],
        images_dir: Optional[Union[str, Path]] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> EvalSummary:
        """
        Evaluate all puzzle-video pairs.
        
        Args:
            videos_dir: Directory containing solution videos.
            images_dir: Directory containing puzzle images. If None, extracts
                        puzzle from video's first frame.
            output_path: Path for output JSON.
        """
        videos_dir = Path(videos_dir)
        images_dir = Path(images_dir) if images_dir else None
        output_path = Path(output_path) if output_path else videos_dir / "results.json"
        
        pairs = self._find_pairs(videos_dir, images_dir)
        if not pairs:
            raise FileNotFoundError(f"No videos found in {videos_dir}")
        
        mode = "image+video" if images_dir else "video-only (first frame as puzzle)"
        print(f"Found {len(pairs)} pairs [{mode}]")
        
        results = []
        for idx, sol_id, img_path, vid_path in tqdm(pairs, desc="Evaluating"):
            result = self._evaluate_pair(idx, sol_id, img_path, vid_path)
            results.append(result)
        
        summary = self._compute_summary(results)
        self._save_json(output_path, images_dir, videos_dir, summary)
        
        print(f"\nResults saved to {output_path}")
        print(f"Accuracy: {summary.accuracy:.2%} ({int(summary.accuracy * summary.success)}/{summary.success})")
        print(f"Mean reward: {summary.mean_reward:.4f} ± {summary.std_reward:.4f}")
        
        if summary.group_stats:
            print(f"\n{'Clue Count':<12} {'Total':<8} {'Accuracy':<12} {'Mean Reward':<16}")
            print("-" * 48)
            for g in summary.group_stats:
                print(f"{g.clue_count:<12} {g.total:<8} {g.accuracy:<12.2%} {g.mean_reward:.4f} ± {g.std_reward:.4f}")
        
        return summary
    
    def _parse_video_filename(self, filename: str) -> tuple[str, str] | None:
        """Parse video filename to extract idx and sol_id."""
        match = self.VIDEO_PATTERN.match(filename)
        if match:
            return match.group(1), match.group(2)
        return None
    
    def _find_pairs(
        self,
        videos_dir: Path,
        images_dir: Optional[Path],
    ) -> list[tuple[str, str, Optional[Path], Path]]:
        """
        Find matched puzzle-video pairs.
        
        Returns:
            List of (idx, sol_id, image_path_or_None, video_path).
        """
        # Build image map if images_dir provided
        image_map = {}
        if images_dir:
            for ext in (".png", ".jpg", ".jpeg"):
                for f in images_dir.glob(f"*{ext}"):
                    image_map[f.stem] = f
        
        video_list = []
        for f in videos_dir.glob("*.mp4"):
            parsed = self._parse_video_filename(f.stem)
            if parsed:
                idx, sol_id = parsed
                if images_dir:
                    # Only include if matching image exists
                    if idx in image_map:
                        video_list.append((idx, sol_id, image_map[idx], f))
                else:
                    # No images_dir: puzzle from first frame
                    video_list.append((idx, sol_id, None, f))
        
        def sort_key(item: tuple) -> tuple:
            idx, sol_id = item[0], item[1]
            try:
                idx_key = (0, int(idx))
            except ValueError:
                idx_key = (1, idx)
            try:
                sol_key = (0, int(sol_id))
            except ValueError:
                sol_key = (1, sol_id)
            return (idx_key, sol_key)
        
        return sorted(video_list, key=sort_key)
    
    def _evaluate_pair(
        self, idx: str, sol_id: str, img_path: Optional[Path], vid_path: Path
    ) -> EvalResult:
        """Evaluate a single puzzle-video pair."""
        try:
            if img_path:
                # Load puzzle from image, solution from video last frame
                puzzle_img = Image.open(img_path).convert("RGB")
                solution_img = self.load_video_last_frame(vid_path)
                puzzle_file = img_path.name
            else:
                # Extract both from video
                puzzle_img, solution_img = self.load_video_frames(vid_path)
                puzzle_file = f"{vid_path.stem}:frame0"
            
            reward, clue_count, puzzle_ocr, solution_ocr = self.evaluate_single(
                puzzle_img, solution_img
            )
            
            return EvalResult(
                idx=idx,
                sol_id=sol_id,
                puzzle_file=puzzle_file,
                video_file=vid_path.name,
                reward=reward,
                clue_count=clue_count,
                puzzle_ocr=puzzle_ocr,
                solution_ocr=solution_ocr,
            )
        except Exception as e:
            return EvalResult(
                idx=idx,
                sol_id=sol_id,
                puzzle_file=img_path.name if img_path else "",
                video_file=vid_path.name,
                reward=0.0,
                clue_count=0,
                puzzle_ocr="",
                solution_ocr="",
                status="error",
                error=str(e),
            )
    
    @staticmethod
    def _compute_summary(results: list[EvalResult]) -> EvalSummary:
        """Compute statistics from results."""
        valid = [r for r in results if r.status == "success"]
        valid_rewards = [r.reward for r in valid]
        perfect = sum(1 for r in valid_rewards if r == 1.0)
        
        from collections import defaultdict
        groups: dict[int, list[float]] = defaultdict(list)
        for r in valid:
            groups[r.clue_count].append(r.reward)
        
        group_stats = []
        for clue_count in sorted(groups.keys()):
            rewards = groups[clue_count]
            group_stats.append(GroupStats(
                clue_count=clue_count,
                total=len(rewards),
                accuracy=sum(1 for r in rewards if r == 1.0) / len(rewards),
                mean_reward=float(np.mean(rewards)),
                std_reward=float(np.std(rewards)),
            ))
        
        return EvalSummary(
            total=len(results),
            success=len(valid),
            failed=len(results) - len(valid),
            accuracy=perfect / len(valid) if valid else 0.0,
            mean_reward=float(np.mean(valid_rewards)) if valid_rewards else 0.0,
            std_reward=float(np.std(valid_rewards)) if valid_rewards else 0.0,
            min_reward=float(np.min(valid_rewards)) if valid_rewards else 0.0,
            max_reward=float(np.max(valid_rewards)) if valid_rewards else 0.0,
            group_stats=group_stats,
            results=results,
        )
    
    def _save_json(
        self,
        output_path: Path,
        images_dir: Optional[Path],
        videos_dir: Path,
        summary: EvalSummary,
    ):
        """Save evaluation results to JSON."""
        data = {
            "config": {
                "images_dir": str(images_dir) if images_dir else None,
                "videos_dir": str(videos_dir),
                "ocr_backend": self.ocr_backend,
                "device": self.device,
                "puzzle_source": "images" if images_dir else "video_first_frame",
            },
            "statistics": {
                "total": summary.total,
                "success": summary.success,
                "failed": summary.failed,
                "accuracy": summary.accuracy,
                "mean_reward": summary.mean_reward,
                "std_reward": summary.std_reward,
                "min_reward": summary.min_reward,
                "max_reward": summary.max_reward,
            },
            "group_stats": [
                {
                    "clue_count": g.clue_count,
                    "total": g.total,
                    "accuracy": g.accuracy,
                    "mean_reward": g.mean_reward,
                    "std_reward": g.std_reward,
                }
                for g in summary.group_stats
            ],
            "results": [
                {
                    "idx": r.idx,
                    "sol_id": r.sol_id,
                    "puzzle_file": r.puzzle_file,
                    "video_file": r.video_file,
                    "reward": r.reward,
                    "clue_count": r.clue_count,
                    "puzzle_ocr": r.puzzle_ocr,
                    "solution_ocr": r.solution_ocr,
                    "status": r.status,
                    "error": r.error,
                }
                for r in summary.results
            ],
        }
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    """CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Sudoku solutions")
    parser.add_argument("--videos-dir", required=True, help="Directory with solution videos")
    parser.add_argument("--images-dir", default=None, help="Directory with puzzle images (optional, uses video first frame if not provided)")
    parser.add_argument("-o", "--output", default=None, help="Output JSON path")
    parser.add_argument("--ocr-backend", default="paddle", choices=["paddle", "got", "vllm"])
    parser.add_argument("--device", default=None, help="Device (e.g., cuda:0)")
    parser.add_argument("--vllm-model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="vLLM model path")
    parser.add_argument("--vllm-tp-size", type=int, default=1, help="vLLM tensor parallel size")
    parser.add_argument("--vllm-gmu", type=float, default=0.9, help="vLLM gpu memory utilization")
    
    args = parser.parse_args()
    
    evaluator = SudokuEvaluator(
        ocr_backend=args.ocr_backend,
        device=args.device,
        vllm_model=args.vllm_model,
        vllm_tp_size=args.vllm_tp_size,
        vllm_gmu=args.vllm_gmu,
    )
    evaluator.evaluate(
        videos_dir=args.videos_dir,
        images_dir=args.images_dir,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()