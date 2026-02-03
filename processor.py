"""Sudoku Reward Model with video support and multiple reward computation strategies."""

from accelerate import Accelerator
from typing import Optional, List, Union, Literal
from PIL import Image
import torch
import copy
import numpy as np

from flow_factory.rewards.abc import PointwiseRewardModel, RewardModelOutput
from flow_factory.hparams import RewardArguments


class SudokuRewardModel(PointwiseRewardModel):
    """
    Reward model for evaluating Sudoku puzzle solutions via OCR.
    
    Supports both image and video inputs. For video, evaluates the last frame.
    """
    
    required_fields = ("prompt", "condition_images")
    
    def __init__(
        self,
        config: RewardArguments,
        accelerator: Accelerator,
        ocr_backend: Literal["got", "paddle"] = "paddle",
        reward_type: Literal["v1", "v2"] = "v1",
    ):
        """
        Args:
            config: Reward model configuration.
            accelerator: Hugging Face Accelerator instance.
            ocr_backend: OCR backend to use ('got' or 'paddle').
            reward_type: Reward computation strategy.
                - 'v1': Ratio of correctly filled cells (tolerates errors).
                - 'v2': Placeholder for future video-specific logic.
        """
        super().__init__(config, accelerator)
        self.ocr_backend = ocr_backend
        self.reward_type = reward_type
        
        if ocr_backend == "got":
            from transformers import AutoProcessor, AutoModelForImageTextToText
            self.model = AutoModelForImageTextToText.from_pretrained(
                "stepfun-ai/GOT-OCR-2.0-hf", device_map=self.device, torch_dtype=torch.bfloat16
            )
            self.processor = AutoProcessor.from_pretrained("stepfun-ai/GOT-OCR-2.0-hf", use_fast=True)
        else:
            self._init_paddle_ocr()

    def _init_paddle_ocr(self):
        """Initialize PaddleOCR with proper device handling."""
        import os
        from paddleocr import PaddleOCR

        device_str = str(self.device) if isinstance(self.device, torch.device) else self.device
        old_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        
        if "cuda" in device_str:
            gpu_id = device_str.split(":")[-1] if ":" in device_str else "0"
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

    def _to_pil(self, img: Union[Image.Image, torch.Tensor, np.ndarray, List]) -> List[Image.Image]:
        """Convert tensor/ndarray/PIL to list of PIL Images."""
        if isinstance(img, list):
            return sum([self._to_pil(x) for x in img], [])
        if isinstance(img, Image.Image):
            return [img]
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()
        img = img.astype(np.float32)
        if img.ndim == 2:
            img = img[None, ..., None]
        elif img.ndim == 3:
            if img.shape[0] in (1, 3, 4) and img.shape[0] < img.shape[-1]:
                img = np.transpose(img, (1, 2, 0))
            img = img[None]
        elif img.ndim == 4 and img.shape[1] in (1, 3, 4) and img.shape[1] < img.shape[-1]:
            img = np.transpose(img, (0, 2, 3, 1))
        vmin, vmax = img.min(), img.max()
        if vmin >= -1.0 and vmax <= 1.0 and vmin < 0:
            img = (img + 1) * 127.5
        elif vmax <= 1.0:
            img = img * 255
        img = np.clip(img, 0, 255).astype(np.uint8)
        return [Image.fromarray(x.squeeze(-1) if x.shape[-1] == 1 else x) for x in img]

    def _split_grid(self, img: Image.Image) -> List[Image.Image]:
        """Split 9x9 sudoku image into 81 cell images."""
        w, h = img.size
        cw, ch = w // 9, h // 9
        return [img.crop((j * cw, i * ch, (j + 1) * cw, (i + 1) * ch)) for i in range(9) for j in range(9)]

    @torch.no_grad()
    def _ocr_grids_got(self, images: List[Image.Image]) -> List[str]:
        """OCR using GOT-OCR model."""
        if not images:
            return []
        
        all_cells = [cell for img in images for cell in self._split_grid(img)]
        all_digits = []
        
        for i in range(0, len(all_cells), self.config.batch_size):
            batch = all_cells[i : i + self.config.batch_size]
            inputs = self.processor(batch, return_tensors="pt").to(self.device)
            generate_ids = self.model.generate(
                **inputs,
                do_sample=False,
                tokenizer=self.processor.tokenizer,
                stop_strings="<|im_end|>",
                max_new_tokens=1,
            )
            texts = self.processor.batch_decode(
                generate_ids[:, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            all_digits.extend(next((c for c in t if c.isdigit()), '0') for t in texts)
        
        return [''.join(all_digits[i * 81 : (i + 1) * 81]) for i in range(len(images))]

    def _ocr_grids_paddle(self, images: List[Image.Image]) -> List[str]:
        """OCR using PaddleOCR - process full grid and map by coordinates."""
        if not images:
            return []
        
        results = []
        for img in images:
            w, h = img.size
            cw, ch = w / 9, h / 9
            img_np = np.array(img.convert('RGB'))
            
            ocr_result = self.ocr.ocr(img_np, cls=False)
            grid = [['0'] * 9 for _ in range(9)]
            
            if ocr_result and ocr_result[0]:
                for item in ocr_result[0]:
                    box, (text, conf) = item[0], item[1]
                    cx = sum(p[0] for p in box) / 4
                    cy = sum(p[1] for p in box) / 4
                    col, row = int(cx // cw), int(cy // ch)
                    if 0 <= row < 9 and 0 <= col < 9:
                        digit = next((c for c in text if c.isdigit()), None)
                        if digit and grid[row][col] == '0':
                            grid[row][col] = digit
            
            results.append(''.join(''.join(row) for row in grid))
        return results

    def _ocr_grids(self, images: List[Image.Image]) -> List[str]:
        """OCR dispatcher based on backend."""
        return self._ocr_grids_got(images) if self.ocr_backend == "got" else self._ocr_grids_paddle(images)

    def _to_grid(self, digits: str) -> List[List[int]]:
        """Convert 81-char string to 9x9 grid."""
        return [[int(digits[i * 9 + j]) for j in range(9)] for i in range(9)]

    def _is_valid_placement(self, grid: List[List[int]], row: int, col: int, num: int) -> bool:
        """Check if placing num at (row, col) violates Sudoku rules."""
        if num == 0:
            return True
        for j in range(9):
            if j != col and grid[row][j] == num:
                return False
        for i in range(9):
            if i != row and grid[i][col] == num:
                return False
        br, bc = 3 * (row // 3), 3 * (col // 3)
        for i in range(3):
            for j in range(3):
                if (br + i, bc + j) != (row, col) and grid[br + i][bc + j] == num:
                    return False
        return True

    def _compute_reward_v1(self, puzzle_str: str, solution_str: str) -> float:
        """
        Compute reward as ratio of correctly filled cells.
        
        Iterates through each newly filled cell. If valid, counts it; if invalid, ignores.
        Returns correct_count / total_filled_count.
        
        Args:
            puzzle_str: 81-char string of original puzzle ('0' for empty).
            solution_str: 81-char string of generated solution.
            
        Returns:
            Ratio of correctly placed digits (0.0 to 1.0), or 0.0 if no digits filled.
        """
        puzzle_grid = self._to_grid(puzzle_str)
        working_grid = copy.deepcopy(puzzle_grid)
        
        correct_count = 0
        total_filled = 0
        
        for idx in range(81):
            row, col = divmod(idx, 9)
            p_digit, s_digit = puzzle_str[idx], solution_str[idx]
            
            # Skip pre-filled cells or unfilled solution cells
            if p_digit != '0' or s_digit == '0':
                continue
            
            total_filled += 1
            num = int(s_digit)
            
            if self._is_valid_placement(working_grid, row, col, num):
                working_grid[row][col] = num  # Fill in for subsequent validation
                correct_count += 1
            # If invalid, leave as 0 (ignore the error)
        
        return correct_count / total_filled if total_filled > 0 else 0.0

    def _compute_reward_v2(self, puzzle_str: str, video_frames: List[Image.Image]) -> float:
        """
        Placeholder for video-specific reward computation (v2).
        
        Args:
            puzzle_str: 81-char string of original puzzle.
            video_frames: List of video frames.
            
        Returns:
            Reward value (currently returns 0.0 as placeholder).
        """
        # TODO: Implement video-specific reward logic
        raise NotImplementedError("Reward type 'v2' is not yet implemented.")

    def _extract_last_frame(self, video: Union[torch.Tensor, np.ndarray, List[Image.Image]]) -> Image.Image:
        """
        Extract the last frame from a video.
        
        Args:
            video: Video as tensor (T,C,H,W), ndarray (T,H,W,C), or list of PIL Images.
            
        Returns:
            Last frame as PIL Image.
        """
        if isinstance(video, list):
            return video[-1] if isinstance(video[-1], Image.Image) else self._to_pil(video[-1])[0]
        if isinstance(video, torch.Tensor):
            video = video.detach().cpu().numpy()
        # Assume shape (T, H, W, C) or (T, C, H, W)
        last_frame = video[-1]
        return self._to_pil(last_frame)[0]

    @torch.no_grad()
    def __call__(
        self,
        prompt: List[str],
        condition_images: List[List[Image.Image]],
        image: Optional[List[Image.Image]] = None,
        video: Optional[List[Union[torch.Tensor, np.ndarray, List[Image.Image]]]] = None,
    ) -> RewardModelOutput:
        """
        Compute rewards for Sudoku solutions.
        
        Args:
            prompt: List of prompts (unused but required by interface).
            condition_images: List of condition image lists. First image is the puzzle.
            image: List of solution images. Mutually exclusive with video.
            video: List of solution videos. Mutually exclusive with image.
            
        Returns:
            RewardModelOutput with computed rewards.
            
        Raises:
            ValueError: If both or neither of image/video are provided.
        """
        if (image is None) == (video is None):
            raise ValueError("Exactly one of 'image' or 'video' must be provided.")
        
        # Extract puzzle images (first frame of condition_images)
        puzzles = [cond[0] for cond in condition_images]
        puzzle_texts = self._ocr_grids(puzzles)
        
        # Extract solution images
        if image is not None:
            solution_images = list(image)
        else:
            solution_images = [self._extract_last_frame(v) for v in video]
        
        solution_texts = self._ocr_grids(solution_images)
        
        # Compute rewards based on reward_type
        if self.reward_type == "v1":
            rewards = [self._compute_reward_v1(p, s) for p, s in zip(puzzle_texts, solution_texts)]
        else:  # v2
            if video is None:
                raise ValueError("Reward type 'v2' requires video input.")
            rewards = [self._compute_reward_v2(p, v) for p, v in zip(puzzle_texts, video)]
        
        return RewardModelOutput(
            rewards=torch.as_tensor(rewards, device=self.device),
            extra_info={"puzzle_texts": puzzle_texts, "solution_texts": solution_texts},
        )