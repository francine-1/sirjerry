import cv2
import numpy as np
from pathlib import Path
import shutil


class CurrencyPreprocessor:
    def __init__(self):
        self.base_path = Path(__file__).parent

        self.original_path       = self.base_path / "datasets"
        self.resized_path        = self.base_path / "datasets_resized"
        self.augmented_path      = self.base_path / "datasets_augmented"
        self.preprocess_path     = self.base_path / "preprocess"
        self.gaussian_blur_path  = self.preprocess_path / "gaussian_blur"
        self.lab_conversion_path = self.preprocess_path / "lab_conversion"
        self.clahe_path          = self.preprocess_path / "clahe"
        self.final_result_path   = self.preprocess_path / "final_result"

        # Only the 6 Philippine banknote denominations — no unknown class
        self.denominations   = ["20", "50", "100", "200", "500", "1000"]
        self.rotation_angles = [30, 90, 180]

        # Must match model input size in trainmodel.py and ml_utils.py
        self.target_size = (224, 224)

    # ------------------------------------------------------------------ #
    #  FOLDER CREATION                                                     #
    # ------------------------------------------------------------------ #

    def create_folders(self):
        folders = [
            self.resized_path,
            self.augmented_path,
            self.gaussian_blur_path,
            self.lab_conversion_path,
            self.clahe_path,
            self.final_result_path,
        ]
        for folder in folders:
            for denom in self.denominations:
                (folder / denom).mkdir(parents=True, exist_ok=True)
        print("  Folders created.")

    # ------------------------------------------------------------------ #
    #  GENERIC IMAGE PROCESSOR                                             #
    # ------------------------------------------------------------------ #

    def process_images(self, source_folder, target_folder, operation):
        for denomination in self.denominations:
            source = source_folder / denomination
            target = target_folder / denomination
            if not source.exists():
                print(f"  Skipping (not found): {denomination}")
                continue
            images = [
                p for p in source.glob("*")
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
            ]
            if not images:
                print(f"  Skipping (empty): {denomination}")
                continue
            print(f"    {denomination}: {len(images)} images")
            for img_path in images:
                try:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        result = operation(img)
                        cv2.imwrite(str(target / img_path.name), result)
                except Exception as e:
                    print(f"    Error on {img_path.name}: {e}")

    # ------------------------------------------------------------------ #
    #  STEP 1 — RESIZE                                                     #
    # ------------------------------------------------------------------ #

    def resize_images(self):
        print("\n[Step 1] Resizing to 224x224...")
        self.create_folders()

        def resize_op(img):
            return cv2.resize(img, self.target_size, interpolation=cv2.INTER_AREA)

        self.process_images(self.original_path, self.resized_path, resize_op)

    # ------------------------------------------------------------------ #
    #  STEP 2 — AUGMENTATION (rotation + horizontal flip)                 #
    # ------------------------------------------------------------------ #

    def augment_images(self):
        print("\n[Step 2] Augmentation (rotation + horizontal flip)...")

        for denomination in self.denominations:
            source = self.resized_path / denomination
            target = self.augmented_path / denomination
            if not source.exists():
                continue

            images = [
                p for p in source.glob("*")
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
            ]
            if not images:
                continue

            # Each original → len(rotation_angles) rotations × 2 (rotated + flipped)
            augment_factor = len(self.rotation_angles) * 2
            print(f"    {denomination}: {len(images)} originals "
                  f"→ ~{len(images) * augment_factor} augmented images")

            for img_path in images:
                try:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue

                    h, w   = img.shape[:2]
                    center = (w // 2, h // 2)

                    for angle in self.rotation_angles:
                        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                        rotated         = cv2.warpAffine(img, rotation_matrix, (w, h))
                        flipped         = cv2.flip(rotated, 1)

                        cv2.imwrite(
                            str(target / f"{img_path.stem}_rot{angle}{img_path.suffix}"),
                            rotated
                        )
                        cv2.imwrite(
                            str(target / f"{img_path.stem}_rot{angle}_flip{img_path.suffix}"),
                            flipped
                        )
                except Exception as e:
                    print(f"    Error on {img_path.name}: {e}")

    # ------------------------------------------------------------------ #
    #  STEP 3 — GAUSSIAN BLUR                                              #
    # ------------------------------------------------------------------ #

    def apply_gaussian_blur(self):
        print("\n[Step 3] Gaussian Blur (5x5)...")

        def blur_op(img):
            return cv2.GaussianBlur(img, (5, 5), 0)

        self.process_images(self.augmented_path, self.gaussian_blur_path, blur_op)

    # ------------------------------------------------------------------ #
    #  STEP 4 — BGR → LAB CONVERSION                                      #
    # ------------------------------------------------------------------ #

    def apply_lab_conversion(self):
        print("\n[Step 4] BGR to LAB color space...")

        def lab_op(img):
            return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

        self.process_images(self.gaussian_blur_path, self.lab_conversion_path, lab_op)

    # ------------------------------------------------------------------ #
    #  STEP 5 — CLAHE (applied to L channel of LAB image)                 #
    # ------------------------------------------------------------------ #

    def apply_clahe(self):
        print("\n[Step 5] CLAHE (clipLimit=5.0, tileGridSize=8x8)...")

        def clahe_op(img):
            # img arrives in LAB color space from Step 4
            l, a, b    = cv2.split(img)
            clahe      = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
            enhanced_l = clahe.apply(l)
            enhanced   = cv2.merge([enhanced_l, a, b])
            # Convert back to BGR so Step 6 sharpening receives a standard image
            return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

        self.process_images(self.lab_conversion_path, self.clahe_path, clahe_op)

    # ------------------------------------------------------------------ #
    #  STEP 6 — SHARPENING (final result)                                 #
    # ------------------------------------------------------------------ #

    def apply_sharpening(self):
        print("\n[Step 6] Final sharpening...")

        # float32 kernel prevents integer overflow inside filter2D
        kernel = np.array(
            [[0, -1,  0],
             [-1,  5, -1],
             [0, -1,  0]],
            dtype=np.float32
        )

        def sharpen_op(img):
            img_f     = img.astype(np.float32)
            sharpened = cv2.filter2D(img_f, -1, kernel)
            # 70% sharpened + 30% original for a natural look
            blended   = cv2.addWeighted(sharpened, 0.7, img_f, 0.3, 0)
            return np.clip(blended, 0, 255).astype(np.uint8)

        self.process_images(self.clahe_path, self.final_result_path, sharpen_op)
        print(f"\n  Final images saved to: {self.final_result_path}")

    # ------------------------------------------------------------------ #
    #  CLEANUP — delete intermediate folders, keep final_result only      #
    # ------------------------------------------------------------------ #

    def cleanup_intermediate(self):
        print("\nCleaning up intermediate folders (keeping final_result)...")
        folders_to_clean = [
            self.resized_path,
            self.augmented_path,
            self.gaussian_blur_path,
            self.lab_conversion_path,
            self.clahe_path,
        ]
        for folder_path in folders_to_clean:
            if folder_path.exists():
                shutil.rmtree(folder_path)
                print(f"  Deleted: {folder_path.name}")
        print("Cleanup done!")

    # ------------------------------------------------------------------ #
    #  STATISTICS                                                          #
    # ------------------------------------------------------------------ #

    def print_statistics(self):
        print("\n" + "=" * 60)
        print("DATASET STATISTICS")
        print("=" * 60)

        total_orig = total_aug = total_final = 0

        for denomination in self.denominations:
            orig_dir  = self.original_path / denomination
            aug_dir   = self.augmented_path / denomination
            final_dir = self.final_result_path / denomination

            orig  = len(list(orig_dir.glob("*")))  if orig_dir.exists()  else 0
            aug   = len(list(aug_dir.glob("*")))   if aug_dir.exists()   else 0
            final = len(list(final_dir.glob("*"))) if final_dir.exists() else 0

            print(f"  {denomination:>6}:  Original={orig:>5}, "
                  f"Augmented={aug:>5}, Final={final:>5}")
            total_orig  += orig
            total_aug   += aug
            total_final += final

        print("-" * 60)
        print(f"  {'TOTAL':>6}:  Original={total_orig:>5}, "
              f"Augmented={total_aug:>5}, Final={total_final:>5}")

        if total_orig > 0:
            print(f"\n  Augmentation factor: {total_aug / total_orig:.1f}x")

        # Balance check — warn if the largest class is more than 2x the smallest
        final_counts = []
        for denomination in self.denominations:
            final_dir = self.final_result_path / denomination
            count = len(list(final_dir.glob("*"))) if final_dir.exists() else 0
            final_counts.append((denomination, count))

        counts_only = [c for _, c in final_counts if c > 0]
        if counts_only:
            ratio   = max(counts_only) / min(counts_only)
            max_cls = max(final_counts, key=lambda x: x[1])
            min_cls = min((x for x in final_counts if x[1] > 0), key=lambda x: x[1])
            if ratio > 2.0:
                print(f"\n  ⚠️  Class imbalance: {max_cls[0]} ({max_cls[1]}) is "
                      f"{ratio:.1f}x larger than {min_cls[0]} ({min_cls[1]}).")
                print("     Consider collecting more images for the smaller class.")
            else:
                print(f"\n  ✅ Class balance OK — max/min ratio = {ratio:.1f}x")

        print("=" * 60)

    # ------------------------------------------------------------------ #
    #  FULL PIPELINE                                                       #
    # ------------------------------------------------------------------ #

    def run_full_pipeline(self):
        print("=" * 60)
        print("  Currency Preprocessing Pipeline")
        print(f"  Denominations : {', '.join(self.denominations)}")
        print(f"  Target size   : {self.target_size[0]}x{self.target_size[1]} px")
        print("=" * 60)

        # Verify all denomination folders exist before starting
        missing = [
            d for d in self.denominations
            if not (self.original_path / d).exists()
        ]
        if missing:
            print("\n  Missing folders in datasets/:")
            for m in missing:
                print(f"    - datasets/{m}/")
            print("\n  Please create the missing folders and add images, then re-run.")
            return

        # Show original image counts
        print("\n  Images found in datasets/:")
        for d in self.denominations:
            count = len([
                p for p in (self.original_path / d).glob("*")
                if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
            ])
            print(f"    {d:>6}: {count} images")

        print("\n  Starting pipeline...\n")
        self.resize_images()
        self.augment_images()
        self.apply_gaussian_blur()
        self.apply_lab_conversion()
        self.apply_clahe()
        self.apply_sharpening()
        self.print_statistics()

        print("\n  NEXT STEPS:")
        print("  1. Review output: preprocess/sharpen(final_result)/")
        print("  2. Upload final_result/ to Kaggle as a new dataset version")
        print("  3. Run trainmodel.py on Kaggle to retrain ResNet50")
        print("  4. Download ResNet50_best.keras and class_indices.json")
        print("     then place them in app/ml_models/")


# ---------------------------------------------------------------------- #
#  ENTRY POINT                                                             #
# ---------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys

    preprocessor = CurrencyPreprocessor()

    if len(sys.argv) > 1 and sys.argv[1] == "--cleanup":
        preprocessor.cleanup_intermediate()
    else:
        preprocessor.run_full_pipeline()