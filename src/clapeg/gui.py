import tkinter as tk

from clapeg.usb_tools import (
    browse_button,
    scan_usb_for_images,
)


class USBImageScanner:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("USB Image Scanner")
        self.setup_gui()

    def setup_gui(self):
        # Variables
        self.usb_path_entry = tk.StringVar()
        self.progress_var = tk.IntVar()
        self.progress_var.set(0)

        # GUI elements
        tk.Label(self.root, text="USB Path:").grid(row=0, column=0, sticky="w", padx=10, pady=5)
        tk.Entry(self.root, textvariable=self.usb_path_entry, width=50).grid(row=0, column=1, padx=10, pady=5)
        tk.Button(self.root, text="Browse", command=self.browse_usb_path).grid(row=0, column=2, padx=5, pady=5)

        self.loading_label = tk.Label(self.root, text="")
        self.loading_label.grid(row=3, column=1, pady=10)

        self.sample_data_label = tk.Label(self.root, text="")
        self.sample_data_label.grid(row=5, column=1, pady=10)

        tk.Button(
            self.root,
            text="Start Detection",
            command=self.start_detection,
        ).grid(row=4, column=1, pady=10)

    def browse_usb_path(self):
        # Function to handle USB path browsing
        browse_button(self.usb_path_entry)

    def start_detection(self):
        # Function to start USB image detection
        try:
            scan_usb_for_images(
                self.usb_path_entry,
                "./images_from_usb/",
                str("metadata_from_usb.csv"),
                self.loading_label,
                self.sample_data_label,
            )
        except Exception as e:
            # Basic error handling for unexpected issues
            print(f"Error: {e}")
            # Consider showing an error message in the GUI

    def run(self):
        # Run the GUI
        self.root.mainloop()


if __name__ == "__main__":
    scanner = USBImageScanner()
    scanner.run()
