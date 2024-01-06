import csv
import os
import shutil
import time

from tkinter import filedialog

import exifread

from PIL import Image
from clapeg.dicom_metadata import generate_report_for_folders, categorize_dicom_by_modality_and_patient

def is_removable_drive(drive):
    """
    Determines whether a given drive is a removable drive.

    Parameters:
    - drive (str): The drive letter to check.

    Returns:
    - bool: True if the drive is removable, False otherwise.
    """
    drive_info = os.popen(f'wmic logicaldisk where caption="{drive}" get drivetype').read()
    return "2" in drive_info


def get_sample_data(csv_file_path):
    """
    Reads a CSV file and retrieves sample data from the first 5 rows.

    Parameters:
    - csv_file_path (str): The path to the CSV file.

    Returns:
    - str: Sample data from the CSV file.
    """
    sample_data = ""
    try:
        with open(csv_file_path, "r", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                sample_data += f"File: {row['File']}, Author: {row['Author']}, Device: {row['Device']}, Exposure: {row['Exposure']}\n"
                if reader.line_num > 5:
                    break
    except Exception as e:
        log_error(f"Error while reading CSV file: {e}")
    return sample_data


def extract_exif_data(image_path):
    """
    Extracts EXIF metadata from an image file.

    Parameters:
    - image_path (str): The path to the image file.

    Returns:
    - dict: Extracted EXIF data as key-value pairs.
    """
    exif_data = {}
    try:
        with open(image_path, "rb") as f:
            tags = exifread.process_file(f)
            for tag, value in tags.items():
                exif_data[tag] = str(value)
    except Exception as e:
        log_error(f"Error extracting EXIF data for {image_path}: {e}")
    return exif_data


def log_error(message):
    """
    Logs an error message with a timestamp to an error log file.

    Parameters:
    - message (str): The error message to log.

    Returns:
    - None
    """
    with open("error_log.txt", "a") as error_log:
        error_log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")


def process_image(file_path, save_file_path, csv_writer):
    """
    Processes an image file, copies it to a destination, extracts metadata,
    and writes metadata to a CSV file.

    Parameters:
    - file_path (str): The path to the original image file.
    - save_file_path (str): The path to save the image copy.
    - csv_writer (CSV writer object): The CSV writer object to write metadata.

    Returns:
    - None
    """
    try:
        shutil.copy2(file_path, save_file_path)
        img = Image.open(file_path)
        exif_data = extract_exif_data(file_path)
        metadata = {
            "File": save_file_path,
            "Width": img.width,
            "Height": img.height,
            "Mode": img.mode,
            "Format": img.format,
            "Size": os.path.getsize(file_path),
            "Author": exif_data.get("Image Artist", ""),
            "Device": exif_data.get("Image Model", ""),
            "Exposure": exif_data.get("EXIF ExposureTime", ""),
        }
        csv_writer.writerow(metadata)
        print(f"Image detected and saved: {file_path} -> {save_file_path}")
    except Exception as e:
        log_error(f"Error processing {file_path}: {e}")


def scan_usb_for_images(usb_path, save_path, csv_file, loading_label, sample_data_label):
    """
    Scans a USB drive for image files, processes them, and writes metadata to a CSV file.

    Parameters:
    - usb_path (str): The path to the USB drive.
    - save_path (str): The path to save processed images.
    - csv_file (str): The path to the CSV file for metadata.
    - loading_label (Tkinter Label): A label for displaying scanning status.
    - sample_data_label (Tkinter Label): A label for displaying sample data.

    Returns:
    - None
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    image_extensions = [".jpg", ".jpeg", ".png", ".gif", ".bmp"]
    try:
        with open(csv_file, "a", newline="", encoding="utf-8") as csv_file:
            fieldnames = ["File", "Width", "Height", "Mode", "Format", "Size", "Author", "Device", "Exposure"]
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)

            if os.stat(csv_file.name).st_size == 0:
                writer.writeheader()

            for root, _, files in os.walk(usb_path):
                for file in files:
                    _, extension = os.path.splitext(file)
                    if extension.lower() in image_extensions:
                        file_path = os.path.join(root, file)
                        save_file_path = os.path.join(save_path, file)
                        process_image(file_path, save_file_path, writer)
    except Exception as e:
        log_error(f"Error handling files: {e}")

    loading_label.config(text="Scanning complete. Ready for the next scan.")
    sample_data = get_sample_data(csv_file)
    sample_data_label.config(text=sample_data)
    categorize_dicom_by_modality_and_patient(usb_path, save_path)
    generate_report_for_folders(save_path)


def detect_plugged_usbs():
    """
    Continuously detects newly plugged removable USB devices
    and initiates scanning for images on them.
    """
    existing_usb_list = []

    while True:
        print("Checking for new devices...")
        result = os.popen("wmic logicaldisk get caption").read()
        current_usb_list = [drive.strip() for drive in result.split("\n") if drive.strip()]

        new_usb_list = [
            drive for drive in current_usb_list if drive not in existing_usb_list and is_removable_drive(drive)
        ]

        for new_usb in new_usb_list:
            print(f"Removable USB Device detected: {new_usb}")
            csv_file_path = f"./metadata_from_{new_usb[0]}.csv"
            scan_usb_for_images(new_usb, f"./images_from_{new_usb[0]}/", csv_file_path)

        existing_usb_list = current_usb_list
        time.sleep(10)


def browse_button(var):
    """
    Opens a file dialog to browse for a directory.

    Parameters:
    - var (Tkinter Variable): A Tkinter variable to set the selected directory.

    Returns:
    - None
    """
    directory = filedialog.askdirectory()
    var.set(directory)
