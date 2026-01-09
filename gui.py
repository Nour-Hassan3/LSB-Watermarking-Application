import tkinter as tk
from tkinter import ttk
from tkinter import filedialog, messagebox
import PIL.Image, PIL.ImageTk
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr, structural_similarity as skimage_ssim
import logging
import os

from lsb_module import lsb_embedd, lsb_extract, add_salt_pepper_noise, compression, blurring, translation_10, rotation_20_degree

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')

original_image = None
watermarked_image = None
attacked_image = None
embedded_blocks = None

def upload_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff")]
    )
    if not file_path:
        return
    global original_image, watermarked_image, attacked_image, embedded_blocks
    try:
        original_image = PIL.Image.open(file_path).convert("RGB")
    except Exception as e:
        logging.error(f"Error opening image: {e}")
        messagebox.showerror("Error", "Failed to open the selected image.")
        return
    original_image = original_image.resize((256, 256))
    watermarked_image = None
    attacked_image = None
    embedded_blocks = None
    photo = PIL.ImageTk.PhotoImage(original_image)
    original_image_label.config(image=photo)
    original_image_label.image = photo
    watermarked_image_label.config(image="", text="Watermarked Image")
    attacked_image_label.config(image="", text="Attacked Image")
    metrics_label.config(text="\nExtracted Message: \nPSNR: -\nSSIM: -\nBER: -\nNC: -")

def embed_watermark():
    global watermarked_image, embedded_blocks
    if not original_image:
        messagebox.showerror("Error", "Please upload an image first.")
        return
    watermark_text = watermark_entry.get()
    if not watermark_text:
        messagebox.showerror("Error", "Please enter a watermark text.")
        return
    algorithm = selected_algorithm.get()
    if algorithm == "Spatial (LSB)":
        try:
            watermarked_image, embedded_blocks = lsb_embedd(original_image, watermark_text)
            photo = PIL.ImageTk.PhotoImage(watermarked_image)
            watermarked_image_label.config(image=photo, text="")
            watermarked_image_label.image = photo
        except Exception as e:
            logging.error(f"LSB Embedding Error: {e}")
            messagebox.showerror("Error", "An error occurred during LSB embedding.")
    else:
        messagebox.showerror("Error", "Only LSB algorithm is implemented in this version.")

def extract_watermark():
    if not watermarked_image:
        messagebox.showerror("Error", "Please embed a watermark before extraction.")
        return
    algorithm = selected_algorithm.get()
    extracted_message = ""
    if algorithm == "Spatial (LSB)":
        if not embedded_blocks:
            messagebox.showerror("Error", "No embedded blocks found for LSB extraction.")
            return
        try:
            extracted_message = lsb_extract(attacked_image if attacked_image else watermarked_image, embedded_blocks)
        except Exception as e:
            logging.error(f"LSB Extraction Error: {e}")
            messagebox.showerror("Error", "An error occurred during LSB extraction.")
    else:
        messagebox.showerror("Error", "Only LSB algorithm is implemented in this version.")
        return

    if not extracted_message:
        messagebox.showinfo("Extraction Result", "No message extracted.")
        return

    calculated_psnr = psnr(original_image, watermarked_image)
    calculated_ssim = ssim(original_image, watermarked_image)
    calculated_ber = ber(watermark_entry.get(), extracted_message)
    calculated_nc = nc(watermark_entry.get(), extracted_message)

    metrics_label.config(
        text=(
            f"Extracted Message: {extracted_message}\n"
            f"PSNR: {calculated_psnr:.2f} dB\n"
            f"SSIM: {calculated_ssim:.4f}\n"
            f"BER: {calculated_ber:.4f}%\n"
            f"NC: {calculated_nc:.4f}"
        )
    )

def apply_attack():
    attack = selected_attack.get()
    global attacked_image
    if not watermarked_image:
        messagebox.showerror("Error", "Please embed a watermark before applying attacks.")
        return
    try:
        if attack == "None":
            attacked_image = watermarked_image.copy()
        elif attack == "JPEG Compression":
            attacked_image = compression(watermarked_image)
        elif attack == "Blurring":
            attacked_image = blurring(watermarked_image)
        elif attack == "Salt & Pepper Noise":
            attacked_image = add_salt_pepper_noise(watermarked_image)
        elif attack == "Rotation (20°)":
            attacked_image = rotation_20_degree(watermarked_image)
        elif attack == "Translation (10px)":
            attacked_image = translation_10(watermarked_image)
        else:
            attacked_image = watermarked_image.copy()
    except Exception as e:
        logging.error(f"Attack Application Error: {e}")
        messagebox.showerror("Error", "An error occurred while applying the attack.")
        return

    try:
        photo = PIL.ImageTk.PhotoImage(attacked_image)
        attacked_image_label.config(image=photo, text="")
        attacked_image_label.image = photo
    except Exception as e:
        logging.error(f"Displaying Attacked Image Error: {e}")
        messagebox.showerror("Error", "Failed to display the attacked image.")

def psnr(original, watermarked):
    original_np = np.array(original.convert('L'), dtype=np.float64)
    watermarked_np = np.array(watermarked.convert('L'), dtype=np.float64)
    if original_np.shape != watermarked_np.shape:
        from skimage.transform import resize
        watermarked_np = resize(watermarked_np, original_np.shape, anti_aliasing=True)
        watermarked_np = np.clip(watermarked_np, 0, 255)
    mse = np.mean((original_np - watermarked_np) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    return 10 * np.log10((max_pixel ** 2) / mse)

def ber(original_watermark, extracted_watermark):
    original_binary = ''.join(format(ord(char), '08b') for char in original_watermark)
    extracted_binary = ''.join(format(ord(char), '08b') for char in extracted_watermark)
    original_bits = np.array(list(original_binary), dtype=int)
    extracted_bits = np.array(list(extracted_binary), dtype=int)
    min_length = min(len(original_bits), len(extracted_bits))
    original_bits = original_bits[:min_length]
    extracted_bits = extracted_bits[:min_length]
    errors = np.sum(original_bits != extracted_bits)
    return (errors / len(original_bits)) * 100

def nc(original_watermark, extracted_watermark):
    original_wm = np.array([ord(char) for char in original_watermark])
    extracted_wm = np.array([ord(char) for char in extracted_watermark])
    min_length = min(len(original_wm), len(extracted_wm))
    original_wm = original_wm[:min_length]
    extracted_wm = extracted_wm[:min_length]
    if len(original_wm) == 0 or len(extracted_wm) == 0:
        return 0.0
    mu_orig = np.mean(original_wm)
    mu_extr = np.mean(extracted_wm)
    numerator = np.sum((original_wm - mu_orig) * (extracted_wm - mu_extr))
    denominator = np.sqrt(np.sum((original_wm - mu_orig) ** 2) * np.sum((extracted_wm - mu_extr) ** 2))
    return 0.0 if denominator == 0 else np.clip(numerator / denominator, 0.0, 1.0)

def ssim(original, watermarked):
    original_np = np.array(original.convert('L'))
    watermarked_np = np.array(watermarked.convert('L'))
    if original_np.shape != watermarked_np.shape:
        from skimage.transform import resize
        watermarked_np = resize(watermarked_np, original_np.shape, anti_aliasing=True)
        watermarked_np = np.clip(watermarked_np, 0, 255)
    return skimage_ssim(original_np, watermarked_np)

def main():
    root = tk.Tk()
    root.title("LSB Watermarking Application")
    root.geometry("1200x700")

    bg_color = "#EAF6FF"
    frame_bg = "#FFFFFF"
    label_fg = "#333333"

    root.configure(bg=bg_color)

    style = ttk.Style()
    style.configure("TFrame", background=frame_bg)
    style.configure("TLabel", background=frame_bg, foreground=label_fg, font=("Arial", 12))
    style.configure("TButton", font=("Arial", 10))
    style.configure("TEntry", fieldbackground="white")
    style.configure("TCombobox", fieldbackground="white")

    header = ttk.Label(root, text="LSB Watermarking Application", font=("Arial", 20, "bold"))
    header.pack(pady=10)

    image_frame = ttk.Frame(root)
    image_frame.pack(pady=10, padx=10, fill="x")

    global original_image_label
    original_image_label = ttk.Label(image_frame, text="Original Image", anchor="center", borderwidth=2, relief="groove")
    original_image_label.grid(row=0, column=0, padx=20, pady=10)

    global watermarked_image_label
    watermarked_image_label = ttk.Label(image_frame, text="Watermarked Image", anchor="center", borderwidth=2, relief="groove")
    watermarked_image_label.grid(row=0, column=1, padx=20, pady=10)

    global attacked_image_label
    attacked_image_label = ttk.Label(image_frame, text="Attacked Image", anchor="center", borderwidth=2, relief="groove")
    attacked_image_label.grid(row=0, column=2, padx=20, pady=10)

    controls_frame = ttk.Frame(root)
    controls_frame.pack(pady=20)

    upload_button = ttk.Button(controls_frame, text="Upload Image", command=upload_image)
    upload_button.grid(row=0, column=0, padx=10, pady=5)

    watermark_label = ttk.Label(controls_frame, text="Watermark Text:")
    watermark_label.grid(row=0, column=1, padx=10, pady=5)
    global watermark_entry
    watermark_entry = ttk.Entry(controls_frame, width=30)
    watermark_entry.grid(row=0, column=2, padx=10, pady=5)

    algorithm_label = ttk.Label(controls_frame, text="Algorithm:")
    algorithm_label.grid(row=0, column=3, padx=10, pady=5)
    global selected_algorithm
    selected_algorithm = tk.StringVar()
    algorithm_dropdown = ttk.Combobox(
        controls_frame,
        textvariable=selected_algorithm,
        width=20,
        state="readonly"
    )
    algorithm_dropdown["values"] = ["Spatial (LSB)"]
    algorithm_dropdown.grid(row=0, column=4, padx=10, pady=5)
    algorithm_dropdown.current(0)

    embed_button = ttk.Button(controls_frame, text="Embed Watermark", command=embed_watermark)
    embed_button.grid(row=0, column=5, padx=10, pady=5)

    attack_label = ttk.Label(controls_frame, text="Attack:")
    attack_label.grid(row=1, column=0, padx=10, pady=5)
    global selected_attack
    selected_attack = tk.StringVar()
    attack_dropdown = ttk.Combobox(
        controls_frame,
        textvariable=selected_attack,
        width=20,
        state="readonly"
    )
    attack_dropdown["values"] = [
        "None",
        "JPEG Compression",
        "Blurring",
        "Salt & Pepper Noise",
        "Rotation (20°)",
        "Translation (10px)"
    ]
    attack_dropdown.grid(row=1, column=1, padx=10, pady=5)
    attack_dropdown.current(0)

    apply_attack_button = ttk.Button(controls_frame, text="Apply Attack", command=apply_attack)
    apply_attack_button.grid(row=1, column=2, padx=10, pady=5)

    extract_button = ttk.Button(controls_frame, text="Extract Watermark", command=extract_watermark)
    extract_button.grid(row=1, column=3, padx=10, pady=5)

    global metrics_label
    metrics_label = ttk.Label(
        root,
        text="\nExtracted Message: \nPSNR: -\nSSIM: -\nBER: -\nNC: -",
        font=("Arial", 12),
        justify="left",
        background=bg_color,
        foreground=label_fg
    )
    metrics_label.pack(pady=10)

    root.mainloop()

if __name__ == "__main__":
    main()
