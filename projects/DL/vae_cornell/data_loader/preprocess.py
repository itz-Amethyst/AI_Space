from pathlib import Path
import re

import cv2
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


class CornellPreprocessor:
    def __init__(
        self,
        input_root,
        output_root="dataset/Images",
        target_size=(224, 224),
    ):
        self.input_root = Path(input_root)
        self.output_root = Path(output_root)
        self.target_size = target_size

        self.output_root.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _resize(self, img_bgr):
        return cv2.resize(
            img_bgr,
            self.target_size,
            interpolation=cv2.INTER_AREA,
        )

    def preprocess_and_save(self, image_path):
        image_path = Path(image_path)

        img = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR,
        )

        if img is None:
            raise ValueError(
                f"Failed to read image: {image_path}"
            )

        img = self._resize(img)

        stem = image_path.stem

        match = re.match(
            r"(pcd\d{4})r?_preprocessed(\d+)",
            stem,
        )

        if match:
            obj_id = match.group(1)
            view_id = match.group(2)

            out_name = (
                f"{obj_id}_{view_id}.png"
            )
        else:
            out_name = f"{stem}.png"

        out_path = (
            self.output_root / out_name
        )

        success = cv2.imwrite(
            str(out_path),
            img,
        )

        if not success:
            raise IOError(
                f"Failed to save image: {out_path}"
            )

        return str(out_path)

    def scan_images(self):
        exts = {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
        }

        return sorted(
            [
                p
                for p in self.input_root.rglob("*")
                if p.suffix.lower() in exts
            ]
        )

    def preprocess_all(self):
        images = self.scan_images()

        saved_paths = []

        for image_path in images:
            saved_path = self.preprocess_and_save(
                image_path
            )

            saved_paths.append(
                saved_path
            )

        return saved_paths


class CornellSplitBuilder:
    def __init__(self, image_root):
        self.image_root = Path(image_root)

    def _extract_object_id(self, filepath):
        stem = Path(filepath).stem

        match = re.match(
            r"(pcd\d{4})",
            stem,
        )

        if match:
            return match.group(1)

        return stem.split("_")[0]

    def collect_files(self):
        exts = {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
        }

        files = sorted(
            [
                p
                for p in self.image_root.rglob("*")
                if p.suffix.lower() in exts
            ]
        )

        return [
            str(path)
            for path in files
        ]

    def split_by_object(
        self,
        test_size=0.2,
        random_state=42,
    ):
        files = self.collect_files()

        if not files:
            raise RuntimeError(
                f"No images found in {self.image_root}"
            )

        object_to_files = {}

        for file_path in files:
            object_id = (
                self._extract_object_id(
                    file_path
                )
            )

            object_to_files.setdefault(
                object_id,
                [],
            ).append(file_path)

        object_ids = sorted(
            object_to_files.keys()
        )

        if len(object_ids) < 2:
            raise RuntimeError(
                "At least two unique objects are "
                "required to create train/test splits."
            )

        train_ids, test_ids = train_test_split(
            object_ids,
            test_size=test_size,
            random_state=random_state,
            shuffle=True,
        )

        train_files = []
        test_files = []

        for object_id in train_ids:
            train_files.extend(
                object_to_files[object_id]
            )

        for object_id in test_ids:
            test_files.extend(
                object_to_files[object_id]
            )

        return (
            train_files,
            test_files,
        )


class ImagePathDataset(Dataset):
    """
    Loads images from paths and returns tensors in [0, 1].
    """

    def __init__(
        self,
        file_paths,
        image_size=(224, 224),
    ):
        self.file_paths = file_paths

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    image_size
                ),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(
            self.file_paths
        )

    def __getitem__(self, idx):
        path = self.file_paths[idx]

        image = Image.open(
            path
        ).convert("RGB")

        image = self.transform(
            image
        )

        return image


class CornellDataModule:
    def __init__(
        self,
        raw_root,
        image_root="dataset/Images",
        image_size=(224, 224),
        batch_size=32,
        num_workers=4,
        test_size=0.2,
        random_state=42,
    ):
        self.raw_root = Path(raw_root)
        self.image_root = Path(image_root)

        self.image_size = image_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.test_size = test_size
        self.random_state = random_state

        self.x_train = None
        self.x_test = None

    def _has_images(self):
        if not self.image_root.exists():
            return False

        exts = {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
        }

        return any(
            path.suffix.lower() in exts
            for path in self.image_root.rglob("*")
        )

    def preprocess(self):
        if self._has_images():
            print(
                f"Using existing dataset: "
                f"{self.image_root}"
            )

            return self._collect_existing_images()

        print(
            f"No prepared images found in "
            f"{self.image_root}"
        )

        print(
            f"Preprocessing images from "
            f"{self.raw_root}..."
        )

        preprocessor = CornellPreprocessor(
            input_root=self.raw_root,
            output_root=self.image_root,
            target_size=self.image_size,
        )

        saved_paths = (
            preprocessor.preprocess_all()
        )

        print(
            f"Saved {len(saved_paths)} images to "
            f"{self.image_root}"
        )

        return saved_paths

    def _collect_existing_images(self):
        exts = {
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
        }

        files = sorted(
            [
                path
                for path in self.image_root.rglob("*")
                if path.suffix.lower() in exts
            ]
        )

        print(
            f"Found {len(files)} existing images "
            f"in {self.image_root}"
        )

        return [
            str(path)
            for path in files
        ]

    def setup(self):
        splitter = CornellSplitBuilder(
            self.image_root
        )

        train_files, test_files = (
            splitter.split_by_object(
                test_size=self.test_size,
                random_state=self.random_state,
            )
        )

        self.x_train = ImagePathDataset(
            train_files,
            image_size=self.image_size,
        )

        self.x_test = ImagePathDataset(
            test_files,
            image_size=self.image_size,
        )

        train_loader = DataLoader(
            self.x_train,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        test_loader = DataLoader(
            self.x_test,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

        print(
            f"Training images: {len(self.x_train)}"
        )

        print(
            f"Validation images: {len(self.x_test)}"
        )

        print(
            f"Train batches: {len(train_loader)}"
        )

        print(
            f"Validation batches: {len(test_loader)}"
        )

        return (
            train_loader,
            test_loader,
        )
