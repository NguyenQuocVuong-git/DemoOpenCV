import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np


class TemplateMatchingDemo:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("OpenCV Demo")
        self.root.geometry("680x260")

        self.image_path: Path | None = None
        self.original_image: np.ndarray | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, padx=16, pady=16)
        container.pack(fill="both", expand=True)

        title = tk.Label(
            container,
            text="",
            font=("Segoe UI", 16, "bold"),
        )
        title.pack(anchor="w", pady=(0, 12))

        description = (
            ""
        )
        tk.Label(container, text=description, justify="left").pack(anchor="w", pady=(0, 12))

        actions = tk.Frame(container)
        actions.pack(anchor="w", pady=(0, 12))

        tk.Button(
            actions,
            text="Import image",
            width=18,
            command=self.load_image,
        ).pack(side="left", padx=(0, 8))

        tk.Button(
            actions,
            text="Select area",
            width=18,
            command=self.pick_template_and_match,
        ).pack(side="left")

        self.path_var = tk.StringVar(value="No image")
        tk.Label(
            container,
            textvariable=self.path_var,
            justify="left",
            wraplength=620,
            fg="#333333",
        ).pack(anchor="w", pady=(0, 12))

        self.result_var = tk.StringVar(
            value=""
        )
        tk.Label(
            container,
            textvariable=self.result_var,
            justify="left",
            wraplength=620,
            fg="#0b5394",
        ).pack(anchor="w")

    def load_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Chon anh goc",
            filetypes=[
                ("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return

        image = cv2.imread(file_path)
        if image is None:
            messagebox.showerror("Error", "Cannot read image. Please try another file.")
            return

        self.image_path = Path(file_path)
        self.original_image = image
        self.path_var.set(f"Image selected: {self.image_path}")
        self.result_var.set("Loaded image successfully")

    def pick_template_and_match(self) -> None:
        if self.original_image is None or self.image_path is None:
            messagebox.showwarning("No image", "Please import an image first.")
            return

        working_image = self.original_image.copy()
        window_name = "Chon vung mau roi nhan ENTER hoac SPACE"

        roi = cv2.selectROI(window_name, working_image, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(window_name)

        x, y, w, h = map(int, roi)
        if w == 0 or h == 0:
            self.result_var.set("Ket qua: Ban chua chon vung mau.")
            return

        template = working_image[y : y + h, x : x + w]
        match_result = cv2.matchTemplate(working_image, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(match_result)

        top_left = max_loc
        bottom_right = (top_left[0] + w, top_left[1] + h)
        center = (top_left[0] + w // 2, top_left[1] + h // 2)

        preview = working_image.copy()
        cv2.rectangle(preview, top_left, bottom_right, (0, 255, 0), 2)
        cv2.putText(
            preview,
            f"Toa do: {top_left}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        result_window = "Ket qua match - Nhan phim bat ky de dong"
        cv2.imshow(result_window, preview)
        cv2.waitKey(0)
        cv2.destroyWindow(result_window)

        self.result_var.set(
            "Ket qua: "
            f"Toa do={top_left}, bottom_right={bottom_right}, "
            f"center={center}"
        )


def main() -> None:
    root = tk.Tk()
    app = TemplateMatchingDemo(root)
    root.mainloop()


if __name__ == "__main__":
    main()
