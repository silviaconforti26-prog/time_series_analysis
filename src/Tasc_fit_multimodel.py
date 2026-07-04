import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.optimize import curve_fit
import pandas as pd
import os
from pathlib import Path
import sys




###### create the directory

base_path = input("Enter directory path for the folder: ")
folder_name = input("Enter folder name (es: sourcename_date_Tasc_results): ")

base_path = Path(base_path).expanduser()
output_path = base_path / folder_name

output_path.mkdir(parents=True, exist_ok=True)

print("Folder created in:", output_path)



### read the file

# Chiede directory base
base_path2 = Path(input("Enter directory path for the file: ").strip()).expanduser()

if not base_path2.is_dir():
    print(f"Error: directory '{base_path}' not found.")
    sys.exit(1)

# Chiede nome file
filename = input("Enter file name: ").strip()

file_path = base_path2 / filename

if not file_path.is_file():
    print(f"Error: file '{file_path}' not found.")
    sys.exit(1)

print("File found at:", file_path)

# read both columns 
# 1 (i=0) time
#2 (i=1) chi2
data = np.genfromtxt(file_path, skip_header=1)

dt = data[:, 0]
chi2 = data[:, 1]

print("File loaded successfully.")
print("First 5 values of dt:", dt[:5])
print("First 5 values of chi2:", chi2[:5])






###################################################################
###################################################################
###################################################################



###################### parameters for plots #######################

#---------------parametri plot
tex_fonts = {
    # Use LaTeX to write all text
    "text.usetex": True,
    "font.family": "serif",
    # Use 10pt font in plots, to match 10pt font in document
    "axes.labelsize": 8*2,
    "font.size": 8*2,
    # Make the legend/label fonts a little smaller
    "legend.fontsize": 8*2,
    "xtick.labelsize": 8*2,
    "ytick.labelsize": 8*2
}

plt.rcParams.update(tex_fonts)

# Crea una proprietà di font in grassetto
bold_font = fm.FontProperties(weight='bold')
#--------------------------------------------



###################################################################
###################################################################
###################################################################

########## first plot for chi2 ####################################
plt.figure(figsize=(9,6))
plt.scatter(dt, chi2, marker='o', s=25, facecolor='lightskyblue', edgecolor='royalblue', linewidth=0.7, alpha=0.9, label=r"$\chi^2$")
plt.xlabel(r"$\Delta T_{\rm asc}$ (s)")
plt.ylabel(r'$\chi^2$')
xmin = float(np.min(dt))
xmax = float(np.max(dt))
plt.xlim(xmin, xmax)
plt.savefig(output_path / "Tasc.png",
            edgecolor='w',
            transparent=False,
            dpi=300,
            bbox_inches='tight')
plt.show() 





###################################################################
###################################################################
###################################################################

###################################################################
#################### DEFINE THE MODELS ############################
###################################################################

def gauss(x, B, mu, sigma, C):
    return B*np.exp(-(x-mu)**2/(2*sigma**2)) + C

def double_gauss(x, B1, mu1, sigma1, B2, mu2, sigma2, C):
    return (B1*np.exp(-(x-mu1)**2/(2*sigma1**2)) +
            B2*np.exp(-(x-mu2)**2/(2*sigma2**2)) + C)

def sinc_model(x, A, x0, w, C):
    return A*np.sinc((x-x0)/w) + C

def gauss_plus_sinc(x, B, mu1, sigma1, A, x0, w, C):
    return (B*np.exp(-(x-mu1)**2/(2*sigma1**2)) +
            A*np.sinc((x-x0)/w) + C)

def double_gauss_plus_sinc(x,
                           B1, mu1, sigma1,
                           B2, mu2, sigma2,
                           A, x0, w,
                           C):
    return (B1*np.exp(-(x-mu1)**2/(2*sigma1**2)) +
            B2*np.exp(-(x-mu2)**2/(2*sigma2**2)) +
            A*np.sinc((x-x0)/w) + C)

def gauss_sinc_gauss(x,
                     B1, mu1, sigma1,
                     A, x0, w,
                     B2, mu2, sigma2,
                     C):
    return (B1*np.exp(-(x-mu1)**2/(2*sigma1**2)) +
            A*np.sinc((x-x0)/w) +
            B2*np.exp(-(x-mu2)**2/(2*sigma2**2)) +
            C)

###################################################################
#################### MODEL SELECTION ###############################
###################################################################

print("\nChoose models for fitting (type 'yes' or 'no'):\n")

use_gauss = input("Fit with single Gaussian? ").strip().lower() == "yes"
use_double_gauss = input("Fit with double Gaussian? ").strip().lower() == "yes"
use_sinc = input("Fit with sinc? ").strip().lower() == "yes"
use_gauss_sinc = input("Fit with Gaussian + sinc? ").strip().lower() == "yes"
use_double_gauss_sinc = input("Fit with double Gaussian + sinc? ").strip().lower() == "yes"
use_gauss_sinc_gauss = input("Fit with Gaussian + sinc + Gaussian? ").strip().lower() == "yes"

print("mu guess =", dt[np.argmax(chi2)])
print("x0 guess =", dt[len(dt)//2])

#use_manual_p0 = input("\nDo you want to manually set p0 values? (yes/no) ").strip().lower() == "yes"

###################################################################
#################### MANUAL P0 FUNCTION ############################
###################################################################

def get_manual_p0(param_names):
    print("\nInsert initial guess values separated by spaces:")
    print("Parameters:", ", ".join(param_names))
    values = input("p0 = ").strip().split()

    if len(values) != len(param_names):
        print("Wrong number of parameters. Using default p0.")
        return None

    return [float(v) for v in values]

###################################################################
#################### FIT FUNCTION #################################
###################################################################

def run_fit(model, default_p0, model_name, param_names):

    print(f"\n--- {model_name} ---")

    # Ask for manual p0 for THIS model
    use_manual = input(f"Do you want to manually set p0 for {model_name}? (yes/no) ").strip().lower() == "yes"

    if use_manual:
        print("\nInsert initial guess values separated by spaces:")
        print("Parameters:", ", ".join(param_names))
        values = input("p0 = ").strip().split()

        if len(values) != len(param_names):
            print("Wrong number of parameters. Using default p0.")
            p0 = default_p0
        else:
            p0 = [float(v) for v in values]
    else:
        p0 = default_p0

    # ===== FIT =====
    try:
        popt, pcov = curve_fit(model, dt, chi2, p0=p0, maxfev=20000)
    except RuntimeError:
        print(f"{model_name} fit did not converge.")
        return

    perr = np.sqrt(np.diag(pcov))

    # ===== Fit statistics =====
    obs = chi2 
    exp = model(dt, *popt)
    residuals = obs - exp
    chi2_fit = np.sum((residuals**2)/exp)
    dof = len(obs) - len(popt)
    chi2_red = chi2_fit / dof

    # ===== Save results =====
    results = pd.DataFrame({
        "parameter": param_names,
        "value": popt,
        "error": perr
    })

    stats_df = pd.DataFrame({
        "parameter": ["chi2_total", "chi2_reduced"],
        "value": [chi2_fit, chi2_red],
        "error": ["", ""]
    })

    results = pd.concat([results, stats_df], ignore_index=True)

    csv_path = output_path / f"{model_name}_fit_results.csv"
    results.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    plot_components = input(f"Do you want to overlay model components for {model_name}? (yes/no) ").strip().lower() == "yes"

    # ===== Plot =====
    x_fit = np.linspace(np.min(dt), np.max(dt), 2000)
    y_fit = model(x_fit, *popt)

    plt.figure(figsize=(9,6))

    plt.scatter(dt, chi2,
                s=25,
                facecolor='lightskyblue',
                edgecolor='deepskyblue',
                linewidth=0.7,
                alpha=0.9,
                label="Data")

    fit_color = "darkturquoise"

    plt.plot(x_fit, y_fit,
             color=fit_color,
             linewidth=1.8,
             label="Total fit")

    plt.fill_between(x_fit, y_fit,
                     color=fit_color,
                     alpha=0.2)

    # ===== Components =====
    if plot_components: 
        if model_name == "single_gauss":
            B, mu, sigma, C = popt
            g = B*np.exp(-(x_fit-mu)**2/(2*sigma**2))
            plt.plot(x_fit, g+C, "--", color="salmon", label="Gaussian", lw=1)

        if model_name == "double_gauss":
            B1, mu1, sigma1, B2, mu2, sigma2, C = popt
            g1 = B1*np.exp(-(x_fit-mu1)**2/(2*sigma1**2))
            g2 = B2*np.exp(-(x_fit-mu2)**2/(2*sigma2**2))
            plt.plot(x_fit, g1+C, "--", color="salmon", label="Gaussian 1", lw=1)
            plt.plot(x_fit, g2+C, "-.", color="mediumaquamarine", label="Gaussian 2", lw=1)

        if model_name == "sinc":
            A, x0, w, C = popt
            s = A*np.sinc((x_fit-x0)/w)
            plt.plot(x_fit, s+C, "--", color="palevioletred", label="Sinc", lw=1)

        if model_name == "gauss_plus_sinc":
            B, mu1, sigma1, A, x0, w, C = popt
            g = B*np.exp(-(x_fit-mu1)**2/(2*sigma1**2))
            s = A*np.sinc((x_fit-x0)/w)
            plt.plot(x_fit, g+C, "--", color="salmon", label="Gaussian", lw=1)
            plt.plot(x_fit, s+C, "-.", color="palevioletred", label="Sinc", lw=1)

        if model_name == "double_gauss_plus_sinc":
            B1, mu1, sigma1, B2, mu2, sigma2, A, x0, w, C = popt
            g1 = B1*np.exp(-(x_fit-mu1)**2/(2*sigma1**2))
            g2 = B2*np.exp(-(x_fit-mu2)**2/(2*sigma2**2))
            s = A*np.sinc((x_fit-x0)/w)
            plt.plot(x_fit, g1+C, "--", color="salmon", label="Gaussian 1", lw=1)
            plt.plot(x_fit, g2+C, ":", color="mediumaquamarine", label="Gaussian 2", lw=1)
            plt.plot(x_fit, s+C, "-.", color="palevioletred", label="Sinc", lw=1)
    
        # -------- Gaussian + Sinc + Gaussian --------
        if model_name == "gauss_sinc_gauss":
            B1, mu1, sigma1, \
            A, x0, w, \
            B2, mu2, sigma2, \
            C = popt
            g1 = B1*np.exp(-(x_fit-mu1)**2/(2*sigma1**2))
            s  = A*np.sinc((x_fit-x0)/w)
            g2 = B2*np.exp(-(x_fit-mu2)**2/(2*sigma2**2))
            plt.plot(x_fit, g1+C,linestyle="--",color="salmon",label="Gaussian 1", lw=1)
            plt.plot(x_fit, s+C,linestyle="-.",color="palevioletred",label="Sinc", lw=1)
            plt.plot(x_fit, g2+C,linestyle=":",color="mediumaquamarine",label="Gaussian 2", lw=1)


    plt.xlabel(r"$\Delta T_{\rm asc}$ (s)")
    plt.ylabel(r"$\chi^2$")
    plt.xlim(np.min(dt), np.max(dt))
    plt.legend(frameon=False)

    plot_path = output_path / f"{model_name}_fit.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Plot saved to {plot_path}")




##------------------------ single models fit 
if use_gauss:
    names = ["B","mu","sigma","C"]
    default_p0 = [np.max(chi2), np.mean(dt), np.std(dt)/5, np.min(chi2)]
    run_fit(gauss, default_p0, "single_gauss", names)

if use_double_gauss:
    names = ["B1","mu1","sigma1","B2","mu2","sigma2","C"]
    default_p0 = [np.max(chi2), np.mean(dt), np.std(dt)/5,
                  np.max(chi2)/2, np.mean(dt)+1, np.std(dt)/5,
                  np.min(chi2)]
    run_fit(double_gauss, default_p0, "double_gauss", names)

if use_sinc:
    names = ["A","x0","w","C"]
    default_p0 = [np.max(chi2), np.mean(dt),
                  (np.max(dt)-np.min(dt))/10,
                  np.min(chi2)]
    run_fit(sinc_model, default_p0, "sinc", names)

if use_gauss_sinc:
    names = ["B","mu","sigma","A","x0","w","C"]
    default_p0 = [np.max(chi2), np.mean(dt), np.std(dt)/5,
                  np.max(chi2)/2, np.mean(dt),
                  (np.max(dt)-np.min(dt))/10,
                  np.min(chi2)]
    run_fit(gauss_plus_sinc, default_p0, "gauss_plus_sinc", names)

if use_double_gauss_sinc:
    names = ["B1","mu1","sigma1","B2","mu2","sigma2","A","x0","w","C"]
    default_p0 = [np.max(chi2), np.mean(dt), np.std(dt)/5,
                  np.max(chi2)/2, np.mean(dt)+1, np.std(dt)/5,
                  np.max(chi2)/3, np.mean(dt),
                  (np.max(dt)-np.min(dt))/10,
                  np.min(chi2)]
    run_fit(double_gauss_plus_sinc, default_p0, "double_gauss_plus_sinc", names)

if use_gauss_sinc_gauss:
    default_p0 = [np.max(chi2), np.mean(dt), np.std(dt)/5,
          np.max(chi2)/3, np.mean(dt),
          (np.max(dt)-np.min(dt))/10,
          np.max(chi2)/2, np.mean(dt)+1, np.std(dt)/5,
          np.min(chi2)]

    names = ["B1","mu1","sigma1","A","x0","w","B2","mu2","sigma2","C"]
    run_fit(gauss_sinc_gauss,default_p0,"gauss_sinc_gauss",names)






