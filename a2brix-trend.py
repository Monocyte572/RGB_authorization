import numpy as np
import scipy
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.optimize import differential_evolution
import warnings

df = pd.read_csv(r"C:\Users\ichan\OneDrive\Desktop\image_RGB_averages.csv")
x_data = df['B']
y_data = df['Brix']

def func(x, L, a, b, Offset):
    return   L / (1.0 + np.exp(-a * (x-b))) + Offset

def sumOfSquaredError(parameterTuple):
    warnings.filterwarnings("ignore")
    val = func(x_data, *parameterTuple)
    return np.sum((y_data - val) ** 2.0)

def generate_Initial_Parameters():
    maxX = max(x_data)
    minX = min(x_data)
    maxY = max(y_data)
    minY = min(y_data)

    parameterBounds = []
    parameterBounds.append([0.0, maxY - minY])
    parameterBounds.append([minX, maxX]) # search bounds for a
    parameterBounds.append([minX, maxX]) # search bounds for b
    parameterBounds.append([0.0, maxY]) # search bounds for Offset

    # "seed" the numpy random number generator for repeatable results
    result = differential_evolution(sumOfSquaredError, parameterBounds, seed=3)
    return result.x

geneticParameters = generate_Initial_Parameters()

# curve fit the test data
fittedParameters, pcov = curve_fit(func, x_data, y_data, geneticParameters)

print('Parameters', fittedParameters)

modelPredictions = func(x_data, *fittedParameters) 

absError = modelPredictions - y_data

SE = np.square(absError) 
MSE = np.mean(SE) 
RMSE = np.sqrt(MSE)
Rsquared = 1.0 - (np.var(absError) / np.var(y_data))
print('RMSE:', RMSE)
print('R-squared:', Rsquared)



# graphics output section
def ModelAndScatterPlot(graphWidth, graphHeight):
    f = plt.figure(figsize=(graphWidth/100.0, graphHeight/100.0), dpi=100)
    axes = f.add_subplot(111)

    # first the raw data as a scatter plot
    axes.plot(x_data, y_data,  'D')

    # create data for the fitted equation plot
    xModel = np.linspace(min(x_data), max(x_data))
    yModel = func(xModel, *fittedParameters)

    # now the model as a line plot 
    axes.plot(xModel, yModel)

    axes.set_xlabel('X Data')
    axes.set_ylabel('Y Data')

    plt.show()
    plt.close('all')

def try_curve_fit(fit_func, x, y, p0=None):
    try:
        popt, pcov = curve_fit(fit_func, x, y, p0=p0, maxfev=10000)
        y_pred = fit_func(x, *popt)
        rmse = np.sqrt(np.mean((y_pred - y) ** 2))
        rsq = 1.0 - (np.sum((y_pred - y) ** 2) / np.sum((y - np.mean(y)) ** 2))
        return popt, rmse, rsq
    except Exception as e:
        return None, None, None

model_funcs = {
    'Linear': (lambda x, a, b: a * x + b, None),
    'Quadratic': (lambda x, a, b, c: a * x**2 + b * x + c, None),
    'Exponential': (lambda x, a, b, c: a * np.exp(b * x) + c, [1, 0.01, 1]),
    'Logarithmic': (lambda x, a, b, c: a * np.log(b * x + 1e-8) + c, [1, 1, 1]), 
    'Power': (lambda x, a, b, c: a * np.power(x, b) + c, [1, 1, 1]),
    'Logistic': (func, geneticParameters) 
}

def compare_models(x, y, model_funcs):
    results = []
    for name, (model, p0) in model_funcs.items():
        popt, rmse, rsq = try_curve_fit(model, x, y, p0)
        if popt is not None:
            results.append({'name': name, 'rmse': rmse, 'r2': rsq, 'params': popt})
    return results

def print_model_results(results):
    print("\n*** 모델별 성능 비교 ***")
    print("{:12s} | {:10s} | {:10s}".format('Model', 'RMSE', 'R^2'))
    print("-"*38)
    for res in results:
        print("{:12s} | {:10.4f} | {:10.4f}".format(res['name'], res['rmse'], res['r2']))
    
    best = sorted(results, key=lambda d: (-d['r2'], d['rmse']))[0]
    print(f"\nBest Model: {best['name']} (R^2={best['r2']:.4f}, RMSE={best['rmse']:.4f})")
    return best


model_results = compare_models(x_data, y_data, model_funcs)
best_model = print_model_results(model_results)


print('\n--- Plotting Best Model ---')
plt.figure(figsize=(8, 6))
plt.plot(x_data, y_data, 'D', label="Data")
xModel = np.linspace(min(x_data), max(x_data), 100)
yModel = model_funcs[best_model['name']][0](xModel, *best_model['params'])
plt.plot(xModel, yModel, label=f"Best Fit: {best_model['name']}", linewidth=2)
plt.xlabel('X Data')
plt.ylabel('Y Data')
plt.legend()
plt.show()

graphWidth = 800
graphHeight = 600
ModelAndScatterPlot(graphWidth, graphHeight)