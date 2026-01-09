import PIL.Image
import PIL.ImageFilter
import numpy as np
import os
import logging

# Set up logging
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')

#############################################
# LSB Embedding Functions
#############################################

def lsb_embedd(image, message, block_size=8, threshold=10):
    """
    Embed a message into an image using LSB in uniform blocks.

    Parameters:
        image (PIL.Image): The original image.
        message (str): The message to embed.
        block_size (int): Size of the blocks to divide the image into.
        threshold (float): Standard deviation threshold to determine uniform blocks.

    Returns:
        PIL.Image: The watermarked image.
        list: List of tuples indicating the top-left coordinates of embedded blocks.
    """
    gray_image = image.convert("L")
    gray_image = gray_image.resize((256, 256))
    gray_array = np.array(gray_image)
    binary_message = ''.join(format(ord(char), '08b') for char in message) + '11111110'  # EOM delimiter
    message_len = len(binary_message)
    data_index = 0

    stego_image = gray_array.copy()
    height, width = stego_image.shape
    embedded_blocks = []

    for i in range(0, height, block_size):
        for j in range(0, width, block_size):
            if data_index >= message_len:
                break
            block = gray_array[i:i + block_size, j:j + block_size]
            std_dev = np.std(block)
            if std_dev < threshold:
                embedded_blocks.append((i, j))
                for x in range(block_size):
                    for y in range(block_size):
                        if data_index < message_len:
                            pixel = int(stego_image[i + x, j + y])
                            stego_image[i + x, j + y] = (pixel & ~1) | int(binary_message[data_index])
                            data_index += 1
    stego_image_pil = PIL.Image.fromarray(stego_image)
    return stego_image_pil, embedded_blocks

#############################################
# LSB Extraction Functions
#############################################

def lsb_extract(stego_image_pil, embedded_blocks, block_size=8):
    """
    Extract a hidden message from an image using LSB in uniform blocks.

    Parameters:
        stego_image_pil (PIL.Image): The watermarked image.
        embedded_blocks (list): List of tuples indicating the top-left coordinates of embedded blocks.
        block_size (int): Size of the blocks to divide the image into.

    Returns:
        str: The extracted message.
    """
    stego_image_array = np.array(stego_image_pil.convert("L"))
    extracted_bits = []
    for (i, j) in embedded_blocks:
        block = stego_image_array[i:i + block_size, j:j + block_size]
        for x in range(block_size):
            for y in range(block_size):
                extracted_bits.append(stego_image_array[i + x, j + y] & 1)
    binary_data = ''.join(map(str, extracted_bits))
    all_bytes = [binary_data[i:i + 8] for i in range(0, len(binary_data), 8)]
    extracted_message = ""
    for byte in all_bytes:
        if byte == "11111110":  # EOM delimiter
            break
        if len(byte) < 8:
            continue  # Skip incomplete bytes
        extracted_message += chr(int(byte, 2))
    return extracted_message

#############################################
# LSB Attack Functions
#############################################

def add_salt_pepper_noise(img, salt_prob=0.01, pepper_prob=0.01):
    """
    Add salt and pepper noise to the image.

    Parameters:
        img (PIL.Image): The input image.
        salt_prob (float): Probability of adding salt noise.
        pepper_prob (float): Probability of adding pepper noise.

    Returns:
        PIL.Image: The noisy image.
    """
    image_array = np.array(img)
    if image_array.ndim == 2:  # Grayscale
        salt_mask = np.random.rand(*image_array.shape) < salt_prob
        pepper_mask = np.random.rand(*image_array.shape) < pepper_prob
    else:  # Color
        salt_mask = np.random.rand(*image_array.shape[:2]) < salt_prob
        pepper_mask = np.random.rand(*image_array.shape[:2]) < pepper_prob
        salt_mask = np.repeat(salt_mask[:, :, np.newaxis], 3, axis=2)
        pepper_mask = np.repeat(pepper_mask[:, :, np.newaxis], 3, axis=2)
    noisy_image = image_array.copy()
    noisy_image[salt_mask] = 255  # Salt
    noisy_image[pepper_mask] = 0    # Pepper
    noisy_image_pil = PIL.Image.fromarray(noisy_image)
    return noisy_image_pil

def compression(img):
    """
    Compress the image using JPEG compression.

    Parameters:
        img (PIL.Image): The input image.

    Returns:
        PIL.Image: The compressed image.
    """
    try:
        compressed_image_path = "compressed_image_temp.jpg"
        # Ensure the image is in a format compatible with JPEG (e.g., RGB)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.save(compressed_image_path, "JPEG", quality=90)
        compressed_image = PIL.Image.open(compressed_image_path)
        os.remove(compressed_image_path)  # Clean up temporary file
        return compressed_image
    except Exception as e:
        logging.error(f"Compression Error: {e}")
        # Return original image if compression fails
        return img

def blurring(img):
    """
    Apply Gaussian blur to the image.

    Parameters:
        img (PIL.Image): The input image.

    Returns:
        PIL.Image: The blurred image.
    """
    blurred_image = img.filter(PIL.ImageFilter.GaussianBlur(radius=1))
    return blurred_image

def translation_10(img):
    """
    Translate the image by 10 pixels in both x and y directions.

    Parameters:
        img (PIL.Image): The input image.

    Returns:
        PIL.Image: The translated image.
    """
    width, height = img.size
    translated_image = img.transform(
        (width, height),
        PIL.Image.AFFINE,
        (1, 0, 10, 0, 1, 10),  # Shift by 10 pixels in both x and y directions
        resample=PIL.Image.BICUBIC
    )
    return translated_image

def rotation_20_degree(img):
    """
    Rotate the image by 20 degrees.

    Parameters:
        img (PIL.Image): The input image.

    Returns:
        PIL.Image: The rotated image.
    """
    rotated_image = img.rotate(20, expand=False, resample=PIL.Image.BICUBIC)
    return rotated_image
