import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv(r"C:\Users\ichan\OneDrive\Desktop\image_RGB_averages.csv")

x1 = df['R']
x2 = df['G']
x3 = df['B']
x4 = df['Hardness']
x5 = df['size']
y = df['Brix'] 

for x in (x1, x2, x3):
    plt.figure()
    plt.plot(x,y, 'ro', label='Lab Values vs Brix')
    plt.xlabel('RGB Values')
    plt.ylabel('Brix')
    plt.title('Brix vs RGB Values')
    plt.legend()
    plt.grid()
    plt.show()

