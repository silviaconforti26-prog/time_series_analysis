import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.optimize import curve_fit
import pandas as pd
import os
from pathlib import Path
import sys
import math
import time



###### create the directory

base_path = input("Enter directory path for the folder: ")
folder_name = input("Enter folder name (es: psrj1023_19feb2025_7-5sec_PF_results): ")

base_path = Path(base_path).expanduser()
output_path = base_path / folder_name

output_path.mkdir(parents=True, exist_ok=True)

print("Folder created in:", output_path)


### read the file

# Chiede directory base
base_path2 = Path(input("Enter directory path for the file: ").strip()).expanduser()

#chiede quanti intervalli sono

# numero intervalli
N = int(input("Enter number of intervals: ").strip())
m = int(input("Enter number of bins per interval (es: 16): ").strip())

# numero finale del file (es: 19 → lc_i_19.qdp)
suffix = input("Enter final number in file name (es: 19, the obs. day): ").strip()



phases, counts, errors = [], [], []

for i in range(1, N+1):
    filename = base_path2 / f"lc_{i}_{suffix}.qdp"
    data = np.genfromtxt(filename, skip_header=3)  # salta le prime 3 righe
    
    phases.append(data[:, 0])   # colonna 0 → phase
    counts.append(data[:, 2])   # colonna 2 → counts
    errors.append(data[:, 3])   # colonna 3 → errors

# converto in array di oggetti (uno per file)
phases = np.array(phases)
counts = np.array(counts)
errors = np.array(errors)




#---------------plot parameters
tex_fonts = {
    # Use LaTeX to write all text
    "text.usetex": True,
    "font.family": "serif",
    # Use 10pt font in plots, to match 10pt font in document
    "axes.labelsize": 8*2,
    "font.size": 8*2,
    # Make the legend/label fonts a little smaller
    "legend.fontsize": 8*2,
    "xtick.labelsize": 6*2,
    "ytick.labelsize": 6*2
}

plt.rcParams.update(tex_fonts)

# Crea una proprietà di font in grassetto
bold_font = fm.FontProperties(weight='bold')

#--------------------------------------------



###########################################################
#
#                 ONLY INTERVALS' PLOTS
#
###########################################################
plot = input(f"Do you want to plot intervals? ").strip().lower() == "yes"

if plot:
    ncols = 6
    nrows = math.ceil(N / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3 * nrows), sharex=True, sharey=True)
    axes = axes.flatten()

    for i in range(N):
        ax = axes[i]
        ax.errorbar(phases[i], counts[i], yerr=errors[i], fmt='o', ms=3, elinewidth=1, capsize=2, color='m', ecolor='violet')
    
        ax.set_title(f"Segment {i+1}", fontsize=9)
        ax.set_xlabel("Phase")
        ax.grid(alpha=0.3)
        #print(i,"%")

    # spegne eventuali pannelli vuoti
    for j in range(N, len(axes)):
        axes[j].axis("off")

    fig.text(0.04, 0.5, "Norm. Counts", va='center', rotation='vertical', fontsize=12)

    plt.tight_layout(rect=[0.05, 0.05, 1, 1])
    plt.savefig(output_path / "solo_profili.png", dpi=300, bbox_inches="tight")
    plt.show()




##########################################################
##########################################################
#####              First fit od the intervals 
#####              5 free parameters 
##########################################################
##########################################################
first_fit = input(f"Do you want to fit intervals? ").strip().lower() == "yes"

if first_fit:
    # --- Funzione di fit ---
    def f1(x, K, A1, x1, A2, x2):
        return K * (1 + abs(A1) * np.sin(2 * np.pi * (x - x1)) + abs(A2) * np.sin(4 * np.pi * (x - x2)))

    # --- Array per i risultati ---
    params1, errors_fit1 = [], []

    # --- Loop sui N segmenti ---
    for i in range(N):
        x = phases[i]
        y = counts[i]
        err = errors[i]

    #p0 = [np.mean(y), 0.1, 0.0, 0.05, 0.0]

        try:
            popt, pcov = curve_fit(f1, x, y, sigma=err, absolute_sigma=True, maxfev=10000)
            perr = np.sqrt(np.diag(pcov))  # incertezze
        except RuntimeError:
            print(f"Fit fallito per segmento {i+1}")
            popt = [np.nan]*5
            perr = [np.nan]*5

        params1.append(popt)
        errors_fit1.append(perr)
        #print(1, "%")

    params1 = np.array(params1)
    errors_fit1 = np.array(errors_fit1)

    ###valori buoni
    #print(*params[17])

    # --- Crea una tabella con i risultati ---
    columns = ["K", "A1", "x1", "A2", "x2"]
    df = pd.DataFrame(params1, columns=columns)
    df_err = pd.DataFrame(errors_fit1, columns=[c+"_err" for c in columns])
    results = pd.concat([df, df_err], axis=1)
    results.index = np.arange(1, N+1)  # segmenti da 1 a N
    print(results)

    # --- (Facoltativo) Salva la tabella ---
    results.to_csv(output_path/"pulse_profile_fit1_results.csv", index_label="Segment")

    fit1 = []
    for i in range(N):
        x_fit = np.linspace(np.min(phases[i]), np.max(phases[i]), 500)
        y_fit = f1(x_fit, *params1[i])
        fit1.append(y_fit)



    # subfolder fot fit
    fit_folder1 = output_path / "fit1_curves"
    fit_folder1.mkdir(parents=True, exist_ok=True)

    for i in range(N):
        x_fit = np.linspace(min(phases[i]), max(phases[i]), 500)
        y_fit = f1(x_fit, *params1[i])
        data = np.column_stack((x_fit, y_fit))
        filename = fit_folder1 / f"fit1_{i:03d}.txt"
        np.savetxt(filename, data, header="Fit1 (column 0= phase,  column 1= fit)")





##########################################################
##########################################################
#####           chi^2 wrt a constant 
#####             
##########################################################
##########################################################

#chi2_variance = input(f"Do you want to compute the chi2 for variance ? ").strip().lower() == "yes"

#if chi2_variance:
T = int(input("Enter number for the chi^2 threshold (es: 25): ").strip())

# converto in array di oggetti (uno per file) solo 16 punti
phases_16bin = (phases[:,0:m])
counts_16bin = (counts[:,0:m])
errors_16bin = (errors[:,0:m])

#lista_fit1 = np.zeros((N,m))
#for i in range(N):
#    lista_fit1[i] = f1(phases_16bin[i], *params1[i])

lista_chi2_1 = []
def chisquare(model, y, err, nparams=3):
    chsq = np.sum((y - model)** 2 / err**2)
    red_chsq =  chsq/(len(model)-nparams)
    return chsq #, red_chsq

## file must be normalized! 
for i in range(N):
    chi2= chisquare(np.ones(m), counts_16bin[i], errors_16bin[i], nparams=1)
    lista_chi2_1.append(chi2)

# Converto lista in array
lista_chi2_1 = np.array(lista_chi2_1)

# ==============================
# FILE 1: tutti i chi2
# ==============================

output_all = output_path / "chi2_all_intervals.txt"
with open(output_all, "w") as f:
    f.write("# Index    Chi2\n")
    for i in range(N):
        f.write(f"{i}    {lista_chi2_1[i]:.6f}\n")

print("File saved:", output_all)


# ==============================
# FILE 2: solo chi2 > T
# ==============================

output_selected = output_path / f"chi2_above_{T}.txt"
with open(output_selected, "w") as f:
    f.write("# Index    Chi2\n")
    for i in range(N):
        if lista_chi2_1[i] > T:
            f.write(f"{i}    {lista_chi2_1[i]:.6f}\n")

print("File saved:", output_selected)

   




##########################################################
##########################################################
#####           Plot of Fit 1
#####             
##########################################################
##########################################################
if first_fit:
    first_fit_plot = input(f"Do you want to plot the first fit results? ").strip().lower() == "yes"

    if first_fit_plot:

        # --- Creazione subplot ---
        ncols = 6
        nrows = math.ceil(N / ncols)

        fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3 * nrows), sharex=True, sharey=True, gridspec_kw={"hspace":0})
        #fig, axes = plt.subplots(40, 6, figsize=(20, 120), sharex=True, sharey=True, gridspec_kw={"hspace":0})

        axes = axes.flatten()


        n_segments = N
        legend = [f"Seg. {i+1}, chi2={lista_chi2_1[i]}" for i in range(n_segments)]

        for i in range(N):
            ax = axes[i]

            ax.scatter(phases[i], counts[i], color='dodgerblue', label = legend[i], s=3)
            # Dati con barre d’errore
            ax.errorbar(
                phases[i], counts[i], yerr=errors[i],
                fmt='o', ms=3, elinewidth=1, capsize=2,
                color='dodgerblue', ecolor='skyblue'
            )

            # Curve fittate
            if not np.isnan(params1[i]).any():
                x_fit = np.linspace(np.min(phases[i]), np.max(phases[i]), 500)
                y_fit = f1(x_fit, *params1[i])
                ax.plot(x_fit, y_fit, color='orange', lw=1.2)

            #ax.set_title(f"Segment {i+1}", fontsize=9)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper right", frameon=False, fontsize=10)

        #toglie pannelli vuoti
        for j in range(N, len(axes)):
            axes[j].axis("off")

        # Etichette comuni
        fig.text(0.5, 0.04, "Phase", ha='center', fontsize=12)
        fig.text(0.04, 0.5, "Norm. Counts", va='center', rotation='vertical', fontsize=12)

        # Layout ordinato
        plt.tight_layout(rect=[0.05, 0.05, 1, 1])
        plt.savefig(output_path/"profili_fit1.png", dpi=300, bbox_inches="tight")
        plt.show()





##########################################################
##########################################################
#####           Fit 2 with three free parameters 
#####             
##########################################################
##########################################################

second_fit = input(f"Do you want to fit fixing x1 and x2? (yes/no) ").strip().lower() == "yes"

if second_fit:
    fi1 = float(input("Enter value for x1 : ").strip())
    fi2 = float(input("Enter value for x2 : ").strip())

    # --- Funzione di fit ---
    def f2(x, K, A1, A2):
        return K * (1 + abs(A1) * np.sin(2 * np.pi * (x - fi1)) + abs(A2) * np.sin(4 * np.pi * (x - fi2)))

    # --- Array per i risultati ---
    params2, errors_fit2 = [], []

    # --- Loop sui N segmenti ---
    for i in range(N):
        x = phases[i]
        y = counts[i]
        err = errors[i]

        p0 = [np.mean(y), 0.1, 0.05]

        try:
            popt2, pcov2 = curve_fit(f2, x, y, sigma=err, absolute_sigma=True, maxfev=10000, p0=p0)
            perr2 = np.sqrt(np.diag(pcov2))  # incertezze
        except RuntimeError:
            print(f"Fit fallito per segmento {i+1}")
            popt2 = [np.nan]*3
            perr2 = [np.nan]*3

        params2.append(popt2)
        errors_fit2.append(perr2)

    params2 = np.array(params2)
    errors_fit2 = np.array(errors_fit2)

    ###valori buoni
    #print(*params[17])

    # --- Crea una tabella con i risultati ---
    columns = ["K new", "A1 new", "A2 new"]
    df = pd.DataFrame(params2, columns=columns)
    df_err = pd.DataFrame(errors_fit2, columns=[c+"_err" for c in columns])
    results2 = pd.concat([df, df_err], axis=1)
    results2.index = np.arange(1, N+1)  # segmenti da 1 a N
    print(results2)

    # --- (Facoltativo) Salva la tabella ---
    results2.to_csv(output_path / "fit2_results.csv", index_label="Segment")

    fit2 = []
    for i in range(N):
        x_fit = np.linspace(np.min(phases[i]), np.max(phases[i]), 500)
        y_fit = f2(x_fit, *params2[i])
        fit2.append(y_fit)



    # subfolder fot fit
    fit_folder2 = output_path / "fit2_curves"
    fit_folder2.mkdir(parents=True, exist_ok=True)


    for i in range(N):
        x_fit = np.linspace(min(phases[i]), max(phases[i]), 500)
        y_fit = f2(x_fit, *params2[i])
        data = np.column_stack((x_fit, y_fit))
        filename = fit_folder2 / f"fit2_{i:03d}.txt"
        np.savetxt(filename, data, header="Fit2 (column 0= phase,  column 1= fit)")


    #####-----results plot 
    second_fit_plot = input(f"Do you want to plot the second fit result? ").strip().lower() == "yes"

    if second_fit_plot:

        ncols = 6
        nrows = math.ceil(N / ncols)

        fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3 * nrows), sharex=True, sharey=True, gridspec_kw={"hspace":0})
        axes = axes.flatten()


        n_segments = N
        legend = [f"Seg. {i+1}, chi2={lista_chi2_1[i]}" for i in range(n_segments)]

        for i in range(N):
            ax = axes[i]

            ax.scatter(phases[i], counts[i], color='mediumseagreen', label = legend[i], s=3)
            # Dati con barre d’errore
            ax.errorbar(
                phases[i], counts[i], yerr=errors[i],
                fmt='o', ms=3, elinewidth=1, capsize=2,
                color='mediumseagreen', ecolor='violet'
            )

            # Curve fittate
            if not np.isnan(params2[i]).any():
                x_fit = np.linspace(np.min(phases[i]), np.max(phases[i]), 500)
                y_fit = f2(x_fit, *params2[i])
                ax.plot(x_fit, y_fit, color='orange', lw=1.2)

            #ax.set_title(f"Segment {i+1}", fontsize=9)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper right", frameon=False, fontsize=10)
    
        #toglie pannelli vuoti
        for j in range(N, len(axes)):
            axes[j].axis("off")

        # Etichette comuni
        fig.text(0.5, 0.04, "Phase", ha='center', fontsize=12)
        fig.text(0.04, 0.5, "Norm. Counts", va='center', rotation='vertical', fontsize=12)

        # Layout ordinato
        plt.tight_layout(rect=[0.05, 0.05, 1, 1])
        plt.savefig(output_path / "profili_fit2.png", dpi=300, bbox_inches="tight")
        plt.show()






########################################################################################
########################################################################################
########################################################################################
#------------------------PULSED FRACTION
#
########################################################################################
########################################################################################

PF_choice = input(f"Do you want to compute PF? ").strip().lower() == "yes"

if PF_choice:

    choice1 = input(f"Do you want to compute PF with fit1 result? ").strip().lower() == "yes"
    choice2 = input(f"Do you want to compute PF with fit2 result? ").strip().lower() == "yes"
    
    if choice1 and choice2:
        print("Choose only one fit for PF.")
        sys.exit()
    
    if not choice1 and not choice2:
        print("No fit selected for PF.")
        sys.exit()

    if choice1:
        the_fit = fit1
        the_f = f1
        the_params = params1
        the_errors = errors_fit1

    if choice2:
        the_fit = fit2
        the_f = f2
        the_params = params2
        the_errors = errors_fit2


    def PF_error_from_fit_array(fit, xfit,f, params, errors, eps_rel=1e-6):
        """
        Calcola PF e il suo errore analitico (propagazione) partendo da:
        - fit: array già calcolato della funzione fittata
        - xfit: array delle ascisse (serve solo per ricalcolare con parametri perturbati)
        - f_model: la funzione del modello
        - popt: parametri ottimali del fit
        - pcov: matrice di covarianza dei parametri
        """

        Imax = np.max(fit)
        Imin = np.min(fit)
        PF = ((Imax - Imin) / (Imax + Imin))*100
    
        n = len(params)
        dPF_dtheta = np.zeros(n)
        eps = eps_rel * (np.abs(params) + 1.0)
    
        for i in range(n):
            thp = params.copy(); thm = params.copy()
            thp[i] += eps[i]
            thm[i] -= eps[i]
        
            fit_p = f(xfit, *thp)
            fit_m = f(xfit, *thm)
        
            PF_p = (np.max(fit_p) - np.min(fit_p)) / (np.max(fit_p) + np.min(fit_p))
            PF_m = (np.max(fit_m) - np.min(fit_m)) / (np.max(fit_m) + np.min(fit_m))
        
            dPF_dtheta[i] = (PF_p - PF_m) / (2 * eps[i])
    
        # errore totale (assumendo parametri indipendenti)
        sigma_PF = (np.sqrt(np.sum((dPF_dtheta * errors)**2)))*100
    
        return PF, sigma_PF


    PF_real = []
    sigma_PF_real = []
    for i in range(N):
        x_fit = np.linspace(np.min(phases[i]), np.max(phases[i]), 500)
        func = PF_error_from_fit_array(the_fit[i], x_fit , the_f , the_params[i], the_errors[i])
        PF, sigma_PF = func
        PF_real.append(PF)
        sigma_PF_real.append(sigma_PF)
    

    #print(PF_real, sigma_PF_real)

    PF_real = np.array(PF_real)
    sigma_PF_real = np.array(sigma_PF_real)

    
    data = np.column_stack((PF_real, sigma_PF_real))
    filename = output_path / "PF.txt"
    np.savetxt(filename, data, header="PF(%)   sigma_PF(%)", fmt="%.6f")


    ################################################################
    ####-----------PF plot only 

    PF_plot = input(f"Do you want to plot only the PF? ").strip().lower() == "yes"
    lighcurve_plot = input(f"Do you want to plot the PF with the lightcurve? ").strip().lower() == "yes"

    if PF_plot or lighcurve_plot:
        duration = float(input("Enter duration of each interval (s): ").strip())
        segments = np.arange(1, N+1)
        time_segments = (segments - 0.5) * duration

    if PF_plot:

        plt.figure(figsize=(15, 6))
        plt.plot(time_segments, PF_real, lw=1, ls='-', color='darkorange')
        plt.errorbar(time_segments, PF_real, yerr=sigma_PF_real, fmt='o', ms=5, mfc='lightskyblue', \
                     mec='dodgerblue', mew=0.9, ecolor='lightsteelblue', elinewidth=1, capsize=3, zorder=3, label=f'Pulsed Fraction ({duration} s)')
        plt.xlabel("Time (s)", fontsize=15)
        plt.ylabel(r"PF $(\%)$", fontsize=15)
        #plt.title("Pulsed Fraction from Fit (Monte Carlo uncertainties)", fontsize=13)
        plt.grid(alpha=0.3)
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(output_path/ "PFs_only.png", dpi=300, bbox_inches="tight")
        plt.show() 



    ########################################################################################
    #------------------------PULSED FRACTION

    if lighcurve_plot:

        file_path3 = Path(
        input("Enter FULL path of the lightcurve file (including filename): ").strip()
        ).expanduser()

        if not file_path3.exists():
            print(f"Error: file '{file_path3}' not found.")
            sys.exit(1)

        if not file_path3.is_file():
            print(f"'{file_path3}' is not a file.")
            sys.exit(1)

        data = np.genfromtxt(file_path3)
        lc_time = data[:, 0]
        lc_intens = data[:, 1]


        #-------------Figura con due subplot, asse x condiviso
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), gridspec_kw={'hspace': 0.0})

        # ----------------- Plot superiore: curva di luce -----------------
        ax1.plot(lc_time, lc_intens,lw=0.5, color='navy', alpha=0.8,label="Optical (no bkg)", zorder=1)
        ax1.set_ylabel("Optical counts/s", fontsize=13)
        ax1.tick_params(axis='y')
        ax1.set_ylim(np.min(lc_intens)*0.98, np.max(lc_intens)*1.02)


        # --- legende e dettagli ---
        ax1.grid(alpha=0.2)
        # per unire le legende da entrambi gli assi:
        lines1, labels1 = ax1.get_legend_handles_labels()
        ax1.legend(lines1 , labels1 , loc='upper right', frameon=True, fontsize=13)

        # ----------------- Plot inferiore: PF -----------------

        ax2.errorbar(
            time_segments, PF_real, yerr=sigma_PF_real,
            fmt='o',
            ms=5,
            mfc='lightskyblue',
            mec='dodgerblue',
            mew=0.9,
            ecolor='lightsteelblue',
            elinewidth=1,
            capsize=3,
            zorder=3,
            label=f'Pulsed Fraction ({duration} s)'
        )

        ax2.plot(time_segments, PF_real,
            lw=1.0, color='darkorange', zorder=2)


        ax2.set_xlabel("Time (s)", fontsize=13)
        ax2.set_ylabel(r"PF $(\%)$", fontsize=13)
        ax2.set_ylim(np.min(PF_real)*0.9, np.max(PF_real)*1.1)
        ax2.grid(alpha=0.2)
        ax2.legend(loc='upper right', frameon=True, fontsize=13)

        # ----------------- Layout e salvataggio -----------------
        plt.tight_layout()
        plt.savefig(output_path/ "PF_and_LC_optical.png", dpi=300, bbox_inches="tight")
        plt.show()




