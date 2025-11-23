import numpy as np
import pandas as pd
from PIL import Image
import os

result_list = []

image_dir = r"C:\Users\ichan\OneDrive\Desktop\image"

for file in os.listdir(image_dir):
    if file.endswith(".jpg"):
        im = Image.open(os.path.join(image_dir, file))
        width, height = im.width // 5, im.height // 5
        im_resized = im.resize((width, height))

        dark_image = im_resized.convert("L")
        dark_pixel = np.array(dark_image)

        
        dark_pixel_count = np.sum(dark_pixel >= 100)
        result_list.append({
            'filename': file,
            'dark_pixel_size': int(dark_pixel_count)
        })


df = pd.DataFrame(result_list)

desktop_path = r"C:\Users\ichan\OneDrive\Desktop"
csv_path = os.path.join(desktop_path, "dark_pixel_sizes.csv")

df.to_csv(csv_path, index=False)

print(f"Dark pixel sizes saved to: {csv_path}")
print(df)
