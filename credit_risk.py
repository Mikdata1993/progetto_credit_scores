# -*- coding: utf-8 -*-
"""
Created on Thu Aug 13 10:09:04 2026

@author: MICHELE
"""

"""
Obiettivo del lavoro è Dato il profilo di un richiedente e le caratteristiche del prestito, 
qual è la probabilità che questo cliente vada in default?

Le variabili sono:
person_age = età del richiedente (inclusa) num
person_income = reddito annuale  (inclusa) num
person_home_ownership = situazione abitativa (inclusa) cat
person_emp_length = anni di lavoro (inclusa) num
loan_intent = finalità del prestito (inclusa) cat
loan_grade = classe di rischio cat
loan_amnt = importo del prestito (inclusa) num
loan_int_rate = tasso di interesse num
loan_status = default (Target) binaria
loan_percent_income = prestito/reddito (inclusa) num
cb_person_default_on_file = default storico (inclusa) binaria
cb_person_cred_hist_length = storia creditizia (inclusa) num
"""
#importo librerie
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
from tabulate import tabulate

#faccio vedere tutte le colonne, righe e impedisce di andare a capo
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)
pd.set_option('display.max_colwidth', None) # Non taglia i testi lunghi all'interno delle celle

#CARICO DATASET
df = pd.read_excel("data/credit_risk_dataset.xlsx")

print("Shape:", df.shape)
#il dataset presenta 32581 righe e 12 variabili
print("\nColonne:", df.columns.tolist())
print("\nTipi di dato:\n", df.dtypes)

#VALORI DUPLICATI
print("\nRighe duplicate:", df.duplicated().sum())
#Abbiamo identificato 165 osservazioni perfettamente duplicate su tutte le variabili 
#disponibili. In assenza di un identificativo univoco non possiamo stabilire se 
#rappresentino lo stesso evento duplicato o due osservazioni realmente identiche. 

df[df.duplicated(keep=False)].sort_values(by=df.columns.tolist()).head(20)
# Le osservazioni risultano perfettamente duplicate su tutte le variabili disponibili.
# In assenza di un identificativo univoco non è possibile dimostrare che rappresentino
# duplicati tecnici; tuttavia, per evitare di attribuire peso multiplo a record
# indistinguibili, nel progetto si decide di mantenere una sola occorrenza per ciascun
# profilo completamente duplicato.

#ELIMINO VALORI DUPLICATI
df = df.drop_duplicates().reset_index(drop=True)
#abbiamo rimosse le righe duplicate, quindi ora sono 32416.

#DATI MANCANTI
print(df.isna().sum())
#solo person_emp_lenght (887) e loan_int_rate (3095) presentano valori mancanti


#DESCRIBE
# Arrotonda il risultato a 2 cifre decimali
print(df.describe(include='all').round(2))
#persone age massima età 144 anni e poi person emp lenght 123 anni sono dei valori
#grandi. Ma prima di eliminarli vediamo quali valori sono plausibili

#VARIABILE LOAN GRADE 
#loan_grade viene esclusa dal modello primario perché può rappresentare
#il risultato di una valutazione creditizia preesistente.
#loan_int_rate viene anch'essa esclusa perché mostra una relazione molto
#stretta con loan_grade ed è plausibilmente influenzata da un processo
#di risk-based pricing.
#La scelta è prudenziale: l'obiettivo è sviluppare una PD scorecard
#basata su caratteristiche del richiedente e del prestito, riducendo
#il rischio di circolarità informativa.

#VARIABILE PERSON AGE
for soglia in [60, 70, 80, 90, 100]:
    n = (df["person_age"] > soglia).sum()
    print(f"Record con età > {soglia}: {n}")
    
#I valori superiori a 100 sono considerati non plausibili per la popolazione 
#oggetto di studio e vengono trattati come osservazioni anomale e quindi saranno
#eliminate.


#VARIABILE PERSON_EMP_LEGHT
# Ordina la tabella per mostrare le età con più NaN assoluti dell'età lavorativa
analisi_missing = df.groupby("person_age")["person_emp_length"].agg(
    Totali="size",
    Missing=lambda x: x.isna().sum(),
    Perc_Missing=lambda x: (x.isna().mean() * 100).round(2))

# Mostra le età con il maggior numero di valori mancanti reali dell'età lavorativa
analisi_missing.sort_values(by="Missing", ascending=False).head(10)
# I valori mancanti risultano più frequenti in alcune fasce di età giovani.
# Questo pattern suggerisce una possibile relazione tra età e disponibilità
# dell'informazione sull'anzianità lavorativa, ma non consente di determinarne
# la causa.

#Verifichiamo se la variabile person_emp_lenght abbia o meno senso perché vediamo 
#che il valore massimo dell'età lavorativa è 123 anni, un valore che non ha senso
for soglia in [20, 30, 40, 50, 60]:
    n = (df["person_emp_length"] > soglia).sum()
    print(f"Record con anzianità lavorativa > {soglia}: {n}")

#La variabile presa così da sola non ha molto senso, infatti va presa in relazione
#con l'eta dei soggetti perché non ha senso che un individuo abbia 21 anni di età ma 
#15 anni di lavoro. Imponiamo un vincolo di plausibilità secondo cui la durata 
#dell'occupazione non deve superare l'età meno 15 anni. Si tratta di una data quality 
#assumption adottata esclusivamente come controllo di plausibilità per il progetto
#e non come regola universale o requisito regolamentare.

vincolo_violato = df["person_emp_length"] > (df["person_age"] - 15)
print(vincolo_violato.sum())
print(df[vincolo_violato][["person_age", "person_emp_length"]])
#Il vincolo incrociato funziona esattamente come doveva: intercetta 
#i 2 record con 123 anni di anzianità lavorativa, il vincolo incrociato età-anzianità 
#non aggiunge altri casi oltre a quelli già estremi — ma il punto metodologico 
#resta valido: è la regola corretta da usare, perché in un dataset diverso 
#(o in produzione, con nuovi dati) potrebbe intercettare casi che una soglia 
#fissa da sola non vedrebbe. Questi record saranno eliminati perché non è plausibile
#che hanno 21/22 anni di età ma con 123 anni lavorativi.

# Verifichiamo se i valori mancanti di 'person_emp_length' contengono informazioni
# relative alla probabilità di default. Nello specifico, controlliamo se il default rate
# varia tra i soggetti per i quali è noto il numero di anni lavorativi e 
#quelli per cui manca.
default_rate_missing = df.loc[df["person_emp_length"].isna(), "loan_status"].mean()
default_rate_present = df.loc[df["person_emp_length"].notna(), "loan_status"].mean()
print(f"Default rate quando emp_length è mancante: {default_rate_missing:.2%}")
print(f"Default rate quando emp_length è presente: {default_rate_present:.2%}")
#Default rate quando emp_length è mancante: 31.68%
#Default rate quando emp_length è presente: 21.59%
#La missingness di person_emp_length risulta associata al target:
#il Default Rate è pari al 31.68% tra i record con valore mancante
#contro il 21.59% tra quelli con valore osservato.
#Questo indica che l'assenza dell'informazione contiene un segnale
#predittivo potenzialmente utile. Tuttavia, questa evidenza non è
#sufficiente per classificare formalmente il meccanismo come MNAR.
# Per preservare l'informazione associata alla missingness viene quindi
# creata una variabile binaria person_emp_length_missing, mentre
# person_emp_length sarà successivamente imputata utilizzando una
# statistica calcolata esclusivamente sul Training Set.

"""
Decisione conseguente: creeremo una variabile binaria person_emp_length_missing 
(0/1) che entra come feature a sé stante, oltre al valore imputato. 
Il modello potrà così "vedere" sia il valore numerico sia il fatto che fosse 
mancante — sono due informazioni diverse.
"""

"""
PULIZIA DATI
"""
# ==============================================================================
# APPLICAZIONE DEL CLEANING - STEP 1: person_age eliminazione valori anamali
# ==============================================================================

df = df[df["person_age"] <= 100].reset_index(drop=True)
#abbiamo eliminato i 5 soggetti che avevano più 100 anni

# ==============================================================================
# APPLICAZIONE DEL CLEANING - STEP 2: person_emp_length (vincolo incrociato)
#eliminazione valori con il vincolo visto in precedenza
# ==============================================================================
df = df[
    (df["person_emp_length"] <= (df["person_age"] - 15))
    | (df["person_emp_length"].isna())].reset_index(drop=True)
#abbiamo eliminato solo i 2 recorc in cui avevano 123 anni di lavoro

# ==============================================================================
# APPLICAZIONE DEL CLEANING - STEP 3: Creazione variabile binaria per 
#missing su person_emp_length
# ==============================================================================

# Creiamo una variabile indicatore (1 se il dato manca, 0 se è presente)
df["person_emp_length_missing"] = df["person_emp_length"].isna().astype(int)
print(f"[CLEAN] Flag creato. Record con emp_length mancante: {df['person_emp_length_missing'].sum()}")
print(df["person_emp_length_missing"].value_counts())
#la variabile originale 'person_emp_length' presentava infatti 887 valori mancanti.

# ==============================================================================
# APPLICAZIONE DEL CLEANING - STEP 4: controllo dei missing su loan int rate
# ==============================================================================
#loan_int_rate presenta una quantità significativa di valori mancanti. 
#Prima di scegliere una strategia di imputazione, è necessario verificare 
#se la presenza di valori mancanti sia associata ad altre caratteristiche del cliente.

#ANALISI MISSING LOAN INT RATE vs LOAN GRADE
missing_rate_by_grade = (
    df.groupby("loan_grade")["loan_int_rate"]
      .agg(
          observations="size",
          missing=lambda x: x.isna().sum()))

missing_rate_by_grade["missing_pct"] = (
    missing_rate_by_grade["missing"]
    / missing_rate_by_grade["observations"]
    * 100).round(2)

print(missing_rate_by_grade)
#La percentuale di missing rimane stabile in un range ristretto (7.8% - 11.2%). 
#non emerge un'associazione evidente tra la missingness di loan_int_rate e loan_grade.


#RELAZIONE TRA LOAN RATE e LOAN GRADE
#Qui non guardiamo QUANTI dati mancano, ma se il tasso di interesse osservato è
#sistematicamente determinato dal grade del status. Possibile leakage indiretto
rate_by_grade = df.groupby("loan_grade")["loan_int_rate"].describe()
print(rate_by_grade)
#La media del tasso di interesse cresce in modo rigorosamente monotono al peggiorare 
#del loan grade (da 7.33% a 20.25%), con una deviazione standard molto contenuta 
#all'interno di ogni classe (~1 punto percentuale). Questo indica una relazione 
#fortissima, tipica di un pricing basato sul rischio (risk-based pricing).
#Resta da valutare se includere la variabile introduca un leakage speculare a 
#quello di 'loan_grade'.


#ANALISI MISSING 'LOAN RATE' vs TARGET 'LOAN STATUS'
#Verifichiamo se la presenza del missing su 'loan_int_rate' è legata alla 
#probabilità di default.

default_rate_missing = (df.loc[df["loan_int_rate"].isna(), "loan_status"].mean())

default_rate_present = (df.loc[df["loan_int_rate"].notna(), "loan_status"].mean())

print(
    f"Default rate - loan_int_rate MISSING: "
    f"{default_rate_missing:.2%}")

print(
    f"Default rate - loan_int_rate PRESENT: "
    f"{default_rate_present:.2%}")
#Default rate - loan_int_rate MISSING: 20.72%
#Default rate - loan_int_rate PRESENT: 21.99%
#Quindi i due gruppi sono molto simili dal punto di vista del rischio. 
#Il fatto che loan_int_rate sia mancante non sembra, da solo, identificare clienti
#molto più rischiosi o molto meno rischiosi. Non emerge un'evidente relazione 
#tra i valori mancanti di loan_int_rate e il default. 
#Non emergono differenze rilevanti nel Default Rate tra osservazioni
#con loan_int_rate mancante e osservato.


#ANALISI MISSING LOAN INT RATE vs LOAN INTENT
#ora vediamo se i valori mancanti del tasso di interesse possano dipendere dal tipo di 
#prestito
missing_rate_by_intent = (
    df.groupby("loan_intent")["loan_int_rate"]
      .agg(
          observations="size",
          missing=lambda x: x.isna().sum()))

missing_rate_by_intent["missing_pct"] = (
    missing_rate_by_intent["missing"]
    / missing_rate_by_intent["observations"]
    * 100).round(2)

print(missing_rate_by_intent)
# Non si osserva alcun pattern evidente: le percentuali di missing sono stabili
# in un range ristretto (8.76% - 10.20%).
# Non emergono quindi evidenze di una forte associazione tra la missingness
# di loan_int_rate e loan_intent.di una relazione significativa 


#LOAN RATE vs PERSON INCOME
#person_income è una variabile continua. Analizzare il valore di ogni singola 
#osservazione non permetterebbe di individuare facilmente eventuali pattern 
#nella missingness. Dividiamo quindi i clienti in 5 gruppi (quintili), 
#ciascuno contenente approssimativamente il 20% delle osservazioni.

# Creiamo 5 fasce di reddito (quintili).
# Ogni fascia contiene approssimativamente il 20% delle osservazioni.
df["income_band"] = pd.qcut(
    df["person_income"],
    q=5,
    duplicates="drop")

# Calcoliamo, per ogni fascia, il numero di osservazioni
# e il numero di valori mancanti di loan_int_rate.
missing_rate_by_income = (
    df.groupby("income_band", observed=True)["loan_int_rate"]
      .agg(
          observations="size",
          missing=lambda x: x.isna().sum()))

# Calcoliamo la percentuale di valori mancanti
# all'interno di ciascuna fascia di reddito.
missing_rate_by_income["missing_pct"] = (
    missing_rate_by_income["missing"]
    / missing_rate_by_income["observations"]
    * 100).round(2)

print(missing_rate_by_income)
#Anche in questo caso non emerge alcun pattern evidente tra i valori mancanti 
#di 'loan_int_rate' e le fasce di reddito. 
#La percentuale di missing si mantiene stabile intorno al 9.5% in tutti
#i quintili. Non emergono quindi pattern evidenti rispetto al reddito.
#Questa evidenza, tuttavia, non è sufficiente per dimostrare formalmente
#che il meccanismo di missingness sia MCAR.

"""
Le analisi effettuate non evidenziano pattern sistematici nella missingness
rispetto alle variabili analizzate. Non emergono quindi evidenze, nell'ambito 
delle analisi svolte, di una missingness fortemente informativa. La percentuale 
di valori mancanti risulta relativamente stabile rispetto a loan_grade, 
loan_intent e person_income, mentre il default rate 
dei clienti con tasso mancante è molto simile a quello dei clienti con tasso osservato.
La decisione sull'utilizzo di loan_int_rate non dipende soltanto dal pattern
dei valori mancanti, ma soprattutto dalla sua natura informativa.
loan_grade e loan_int_rate vengono escluse dal modello primario perché
potrebbero riflettere una valutazione del rischio o un processo di pricing
già esistenti. La scelta è prudenziale e mira a costruire una PD scorecard
basata su informazioni del richiedente e del prestito, riducendo il rischio
di circolarità informativa.

FEATURES (entrano nel training):
- person_age
- person_income
- person_home_ownership
- person_emp_length
- person_emp_length_missing
- loan_intent
- loan_amnt
- loan_percent_income
- cb_person_default_on_file
- cb_person_cred_hist_length

SERVICE_COLS (escluse dal training, tenute per analisi/benchmark):
- loan_grade
- loan_int_rate
"""

# ==============================================================================
# EDA
# ==============================================================================
#La variabile target LOAN STATUS indica se esiste la prob di default o meno
#La variabile loan status è asimmetrica dove il 22% presenta la probabilità di default
df['loan_status'].value_counts(normalize=True)*100

plt.figure(figsize=(8,4), dpi=100)
plt.style.use("ggplot")
plt.pie(df["loan_status"].value_counts(), labels=['No Default', 'Default'], 
        colors=['#7F8C8D', '#800020'],
        textprops={'color': 'black', 'weight': 'bold'},
        wedgeprops={'edgecolor':'#000000'},
        explode = (0.1, 0), autopct='%1.1f%%')
plt.title("Distribuzione della variabile Loan Status")
plt.savefig('figures/default.png', dpi=300, bbox_inches="tight") # Aggiungi questa riga
plt.show()

#------------------------------------------------------------------------------
#EDA VARIABILI NUMERICHE
#------------------------------------------------------------------------------
numerical_features = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]

summary_table = df.groupby("loan_status")[numerical_features].mean().round(2).T
summary_table.columns = ["Non-Default (0)", "Default (1)"]
print("\n" + tabulate(summary_table, headers='keys', tablefmt='fancy_grid'))


#grafici
# Style "Corporate Executive"
# Style "Financial Times / Corporate Executive"
plt.style.use('seaborn-v0_8-white')
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
axes = axes.flatten()
# Palette Istituzionale: Neutro (Grigio) vs Focus Risk (Bordeaux)
corporate_palette = {0: "#8c8c8c", 1: "#b2182b"}
for i, col in enumerate(numerical_features):
    ax = axes[i]    
    # 1. Barplot elegante con larghezza ridotta
    sns.barplot(
        data=df, 
        x="loan_status", 
        y=col, 
        estimator='mean', 
        errorbar=None, 
        palette=corporate_palette, 
        hue="loan_status",
        legend=False,
        ax=ax,
        width=0.45
    )    
    # 2. Titoli e Sub-etichette puliti
    clean_title = col.replace("_", " ").title()
    ax.set_title(f"Mean {clean_title}", fontsize=11, fontweight='bold', color='#222222', pad=12)    
    # Pulizia Asse X (Rimuoviamo la label ridondante in basso)
    ax.set_xlabel("")
    ax.set_xticklabels(["Non Default", "Default"], fontsize=9.5, fontweight='medium', color='#333333')
    ax.set_ylabel("")    
    # 3. Data Labels intelligenti con formattazione finanziaria avanzata
    for p in ax.patches:
        h = p.get_height()        
        # Formattazione condizionale avanzata
        if "income" in col or "amnt" in col:
            val_str = f"${h:,.0f}" if h >= 1000 else f"${h:.2f}"
        elif "percent" in col:
            val_str = f"{h:.1%}" # Converte 0.25 in 25.0% o 0.15 in 15.0%
        elif h < 1:
            val_str = f"{h:.2f}"
        else:
            val_str = f"{h:.1f}"            
        ax.annotate(
            val_str, 
            (p.get_x() + p.get_width() / 2., h), 
            ha='center', va='bottom', 
            fontsize=9.5, fontweight='bold', color='#111111',
            xytext=(0, 4), textcoords='offset points'
        )        
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)    
    # 4. Spine e griglie minimali
    sns.despine(top=True, right=True, left=True)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, color='#cccccc')
    ax.xaxis.grid(False)
# Super-titolo con chiarimento del Target (elimina la necessità di spiegare 0/1 in ogni grafico)
plt.suptitle(
    "Univariate Analysis: Numerical Features by Default Status\n"
    "Comparison between Solvent Customers (Non Default) and Defaulters (Default)", 
    fontsize=13, fontweight='bold', color='#111111', y=1.01
)
plt.tight_layout()
plt.show()
"""
L'analisi del barplot evidenzia la direzione e l'intensità della relazione
lineare tra ciascuna feature numerica e il target `loan_status`.

loan_percent_income presenta la correlazione positiva più elevata con il
target. Valori maggiori del rapporto prestito/reddito risultano associati,
nel campione osservato, a una maggiore incidenza di default.

person_income presenta invece la correlazione negativa più marcata (-0.17):
livelli di reddito più elevati risultano associati a una minore frequenza
di default.

loan_amnt (0.11) mostra una lieve associazione positiva con il target,
mentre person_emp_length (-0.09) presenta una lieve associazione negativa.

person_age e cb_person_cred_hist_length mostrano correlazioni lineari
prossime a zero (-0.02). Questo non implica necessariamente assenza di
potere predittivo, poiché eventuali relazioni non lineari non vengono
catturate dalla correlazione di Pearson.

Sarà quindi necessario analizzarne 
la relazione con il default attraverso tecniche più appropriate, come binning e 
successivamente WoE.
"""
#BOXPLOTS (DISTRIBUZIONI, MEDIANE ED OUTLIERS)
fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
axes = axes.flatten()
for i, col in enumerate(numerical_features):
    ax = axes[i]    
    # Boxplot analitico
    sns.boxplot(
        data=df,
        x="loan_status",
        y=col,
        palette=corporate_palette,
        hue="loan_status",
        legend=False,
        ax=ax,
        width=0.4,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.3} # Outliers discreti
    )    
    clean_title = col.replace("_", " ").title()
    ax.set_title(f"Distribution & Outliers: {clean_title}", fontsize=11, 
                 fontweight='bold', color='#222222', pad=12)
    ax.set_xlabel("")
    ax.set_xticklabels(["Non Default", "Default"], fontsize=9.5, fontweight='medium', 
                       color='#333333')
    ax.set_ylabel(clean_title, fontsize=9.5, color='#555555')    
    # Formattazione asse Y per le variabili monetarie
    if "income" in col and "percent" not in col or "amnt" in col:
        ax.yaxis.set_major_formatter('${x:,.0f}')
    elif "percent" in col:
        ax.yaxis.set_major_formatter('{x:.0%}')        
    sns.despine(top=True, right=True)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, color='#cccccc')
    ax.xaxis.grid(False)
plt.suptitle(
    "Numerical Features Distribution & Outliers Analysis (Boxplots)\n"
    "Assessment of Skewness, Interquartile Ranges (IQR) and Extreme Values", 
    fontsize=13, fontweight='bold', color='#111111', y=1.01
)
plt.tight_layout()
plt.show()

"""
I boxplot evidenziano una forte asimmetria positiva del reddito, con valori
estremi nella coda destra.
Per alcune variabili le differenze tra Default e Non-Default osservate nelle
medie risultano coerenti anche con la posizione delle distribuzioni, ma la
presenza di outlier e asimmetrie suggerisce di non basare la valutazione del
potere predittivo esclusivamente su statistiche di sintesi.
person_age e cb_person_cred_hist_length mostrano invece distribuzioni
ampiamente sovrapposte tra le due classi.
Questo non consente di concludere che tali variabili siano prive di potere
predittivo: la relazione con il target potrebbe essere debole o non lineare.
Per questo motivo le feature numeriche verranno successivamente analizzate
attraverso binning e Weight of Evidence.
"""
#ANALISI DI CORRELAZIONE
#L'analisi di correlazione aiuta a esaminare la forza e la direzione 
#delle relazioni lineari tra le caratteristiche numeriche e la variabile target. 
#Ciò fornisce una visione statistica iniziale del dataset prima di costruire i 
#modelli di apprendimento automatico. Nota: la correlazione misura l'associazione, 
#non la causalità. Inoltre, non cattura ogni tipo di relazione che un modello 
#di apprendimento automatico può apprendere.

# Assicuriamoci che loan_status sia incluso nella matrice di correlazione
cols_for_corr = list(numerical_features)
if "loan_status" in df.columns and "loan_status" not in cols_for_corr:
    cols_for_corr.append("loan_status")

corr = df[cols_for_corr].corr()

# 1. MATRICE DI CORRELAZIONE (HEATMAP)
plt.style.use('seaborn-v0_8-white')
plt.figure(figsize=(10, 7), dpi=100)
# Maschera per nascondere la parte superiore ridondante
mask = np.triu(np.ones_like(corr, dtype=bool))
# Heatmap
sns.heatmap(
    corr, 
    mask=mask, 
    annot=True, 
    fmt=".2f", 
    cmap="Blues", 
    vmin=-0.3, 
    vmax=1, 
    square=True, 
    linewidths=1,
    linecolor='white',
    annot_kws={"weight": "bold", "size": 10},
    cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient"})
plt.title("Numerical Features Correlation Matrix (Pearson)", fontsize=12, fontweight='bold', pad=15, color='#111111')
plt.xticks(rotation=30, ha='right', fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.show()
"""
L'analisi della matrice di correlazione lineare di Pearson tra le feature numeriche 
evidenzia dinamiche fondamentali per la strutturazione del modello di rischio. 
L'elemento di maggior rilievo è forte collinearità tra l'età del richiedente 
(person_age) e la durata della sua storia creditizia (cb_person_cred_hist_length), 
caratterizzate da un coefficiente pari a 0.88. Questa relazione lineare molto elevata indica 
una ridondanza informativa e suggerisce di valutare l'eliminazione o la combinazione 
di una delle due variabili nelle fasi successive per evitare problemi di 
multicollinearità, in particolare nei modelli lineari o logistici.
Si osserva inoltre correlazione positiva moderata (0.57) tra l'importo del prestito 
(loan_amnt) e l'impatto sul reddito (loan_percent_income), affiancata da una 
correlazione negativa (-0.29) tra il reddito annuo (person_income) e il 
medesimo rapporto loan_percent_income. Questo comportamento rispecchia 
la naturale dinamica per cui l'incidenza della rata cresce all'aumentare della somma 
richiesta e decresce all'aumentare del reddito disponibile. 
Per le altre coppie di variabili numeriche non emergono, in questa fase,
correlazioni lineari di entità comparabile. La presenza di eventuali
problemi di multicollinearità verrà comunque verificata successivamente
sulle feature effettivamente utilizzate dal modello.
"""

#BARPLOT DEDICATO: CORRELAZIONE DELLE FEATURE CON IL TARGET (LOAN STATUS)
target_corr = corr["loan_status"].drop("loan_status").sort_values(ascending=False)
plt.figure(figsize=(9, 4.5), dpi=100)
# Assegnazione dinamica del colore: Rosso per correlazione positiva, Blu per negativa
colors = ['#b2182b' if x > 0 else '#2166ac' for x in target_corr.values]
ax = sns.barplot(
    x=target_corr.values, 
    y=target_corr.index, 
    palette=colors,
    hue=target_corr.index,
    legend=False)
# Titoli e Formattazione
plt.title("Pearson Correlation with Target (Loan Status)", fontsize=12, fontweight='bold', pad=15, color='#111111')
plt.xlabel("Correlation Coefficient", fontsize=9.5, color='#333333')
plt.axvline(0, color='#555555', linestyle='--', linewidth=1)

# Etichette numeriche sulle barre
for p in ax.patches:
    width = p.get_width()
    offset = 0.01 if width >= 0 else -0.04
    ax.annotate(
        f"{width:.2f}", 
        (width + offset, p.get_y() + p.get_height() / 2.),
        ha='left' if width >= 0 else 'right', 
        va='center', 
        fontsize=9, 
        fontweight='bold',
        color='#111111')
ax.set_xlim(-0.35, 0.45)
sns.despine(top=True, right=True)
plt.grid(axis='x', linestyle='--', alpha=0.4, color='#cccccc')
plt.tight_layout()
plt.show()

"""
L'analisi del barplot evidenzia l'impatto e la direzione della relazione 
lineare tra ciascuna feature numerica e il target di default (`loan_status`):
Loan Percent income è la variabile con la correlazione positiva più marcata. 
Un rapporto più elevato tra rata del prestito e reddito aumenta significativamente 
la probabilità di default.
Person Income Presenta la correlazione negativa più forte (-0.17) con il target, 
indicando che un reddito annuo più alto riduce la probabilità di insolvenza.
Importo del Prestito e Anzianità Lavorativa (`loan_amnt = 0.11`, 
`person_emp_length = -0.09`): L'ammontare del finanziamento mostra una lieve 
associazione positiva con il rischio, mentre un'anzianità lavorativa maggiore 
funge leggermente da fattore mitigante.
Ininfluenza Lineare (`person_age` e `cb_person_cred_hist_length` = -0.02):
Sia l'età del richiedente sia la durata della storia creditizia mostrano una 
correlazione lineare trascurabile rispetto al target.
"""

#------------------------------------------------------------------------------
#EDA VARIABILI CATEGORICHE
#------------------------------------------------------------------------------
categorical_features = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file"]

for col in categorical_features:
    tabella = df.groupby(col)["loan_status"].agg(
        Totale_Clienti="count",
        Numero_Default="sum",
        Default_Rate=lambda x: f"{x.mean()*100:.2f}%"
    ).reset_index()
    
    print(f"\n--- Analisi Categoriale: {col} ---")
    print(tabulate(tabella, headers='keys', tablefmt='fancy_grid'))

#grafico
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
axes = axes.flatten()
# Colore Istituzionale per il Default Rate
focus_color = "#b2182b"
for i, col in enumerate(categorical_features):
    ax = axes[i]    
    # 1. Calcolo del Default Rate % per categoria
    cat_summary = (
        df.groupby(col)["loan_status"]
          .agg(Total="count", Default_Rate="mean")
          .reset_index()
    )
    cat_summary["Default_Rate_Pct"] = cat_summary["Default_Rate"] * 100    
    # Ordiniamo per Default Rate decrescente per una lettura più chiara
    cat_summary = cat_summary.sort_values(by="Default_Rate_Pct", ascending=False)    
    # 2. Grafico a barre del Default Rate
    sns.barplot(
        data=cat_summary,
        x=col,
        y="Default_Rate_Pct",
        color=focus_color,
        ax=ax,
        width=0.45
    )    
    # 3. Formattazione Titoli e Assi
    clean_title = col.replace("_", " ").title()
    ax.set_title(f"Default Rate by {clean_title}", fontsize=11, fontweight='bold', color='#222222', pad=12)
    ax.set_xlabel("")
    ax.set_ylabel("Default Rate (%)", fontsize=9.5, color='#333333')
    ax.tick_params(axis='x', rotation=15) # Inclinazione per leggibilità    
    # 4. Data Labels sopra le barre (% di Default e Conteggio)
    for p in ax.patches:
        h = p.get_height()
        ax.annotate(
            f"{h:.1f}%", 
            (p.get_x() + p.get_width() / 2., h), 
            ha='center', va='bottom', 
            fontsize=9.5, fontweight='bold', color='#111111',
            xytext=(0, 4), textcoords='offset points'
        )        
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)    
    # Linea di benchmark: Default Rate medio globale (~21.8%)
    overall_default_rate = df["loan_status"].mean() * 100
    ax.axhline(overall_default_rate, color='#555555', linestyle='--', alpha=0.7, linewidth=1.2)    
    # Spine e griglie minimali
    sns.despine(top=True, right=True)
    ax.yaxis.grid(True, linestyle='--', alpha=0.4, color='#cccccc')
    ax.xaxis.grid(False)
plt.suptitle(
    "Categorical Features Risk Analysis: Default Rate Comparison\n"
    "Dotted line represents the Overall Portfolio Default Rate (~21.8%)", 
    fontsize=13, fontweight='bold', color='#111111', y=1.03
)
plt.tight_layout()
plt.show()

"""
L'analisi delle variabili categoriche evidenzia differenze rilevanti nei
Default Rate osservati tra le diverse categorie.

1) person_home_ownership
I clienti appartenenti alle categorie RENT e OTHER presentano Default Rate
più elevati, intorno al 31%, rispetto alla media del campione.
Le categorie OWN e MORTGAGE mostrano invece Default Rate sensibilmente più
contenuti, rispettivamente circa 7.5% e 12.6%.
Queste differenze evidenziano una forte associazione empirica tra la
situazione abitativa e il rischio osservato nel dataset.
La categoria OTHER rappresenta una quota molto contenuta della popolazione
e presenta un Default Rate simile a RENT. L'eventuale accorpamento tra le
due categorie verrà comunque affidato alla fase successiva di Optimal
Binning, evitando di imporre manualmente una struttura prima della
modellazione.

2) loan_intent
Le finalità DEBTCONSOLIDATION, MEDICAL e HOMEIMPROVEMENT presentano i
Default Rate più elevati, mentre VENTURE ed EDUCATION mostrano valori più
contenuti.
La variabile sembra quindi contribuire alla segmentazione del rischio,
senza implicare che la finalità del prestito determini causalmente il default.

3) cb_person_default_on_file
La presenza di un precedente default registrato è associata a un Default
Rate sensibilmente superiore rispetto ai soggetti senza precedenti
default.
Il risultato suggerisce un forte contenuto informativo della variabile
rispetto al rischio futuro, che verrà quantificato successivamente tramite
WoE e Information Value.
"""

#------------------------------------------------------------------------------
#EDA ANALISI BIVARIATA TRA STATUS LOAN E LE VARIABILI CANDIDATE
#------------------------------------------------------------------------------
#La correlazione di Pearson misura esclusivamente l'associazione lineare tra una 
#variabile e il target. Una correlazione prossima a zero non implica quindi 
#necessariamente assenza di potere predittivo. Attraverso il binning possiamo 
#osservare il Default Rate nelle diverse fasce della variabile e verificare 
#l'eventuale presenza di pattern non lineari o non monotoni.

# ==============================================================================
#1)PERSON AGE 
# ==============================================================================
# Definizione di bin e relative etichette (scegli la versione che preferisci)
age_bins = [18, 25, 30, 35, 40, 50, 100]

#Etichette numeriche ben formattate (Consigliata per la Data Science)
age_labels_num = ['18-24', '25-29', '30-34', '35-39', '40-49', '50+']

# Assegnazione delle fasce d'età
df["age_band"] = pd.cut(
    df["person_age"],
    bins=age_bins,
    labels=age_labels_num, # Sostituisci con age_labels_text se preferisci il testo
    right=False)

# Calcolo aggregato e percentuale in un unico passaggio
age_analysis = (
    df.groupby("age_band", observed=True)["loan_status"]
      .agg(
          observations="size",
          defaults="sum",
          default_rate="mean"
      )
      .assign(
          default_rate=lambda x: (x["default_rate"] * 100).round(2),
          non_defaults=lambda x: x["observations"] - x["defaults"]
      )
      .reset_index())

print(tabulate(
        age_analysis,
        headers=["Fascia d'Età","Osservazioni","Default","Tasso Default (%)",
                 "Non Default",],
        tablefmt="fancy_grid",
        showindex=False,
        colalign=("left","right","right","right","right",)))
#18-24 defaul rate = 23.34%
#25-29 defaul rate = 21.41%
#30-34 defaul rate = 20.05%
#35-39 defaul rate = 20.66%
#40-49 defaul rate = 20.34%
#>= 50 defaul rate = 25.37%
#L'analisi per bin rivela una relazione non monotona tra l'età dei richiedenti e 
#il rischio di insolvenza: Il tasso di default scende progressivamente dal 23.34% della 
#fascia più giovane (`18-24`) fino al minimo del 20.05% nella fascia `30-34`, 
#stabilizzandosi poi attorno al ~20% fino ai 49 anni. Inversione e Picco nella Fascia 
#Senior (`50+`) in cui si registra il tasso di insolvenza più elevato dell'intero 
#dataset (25.37%). Però, tale classe prensenta il numero di osservazioni più bassa 
#335 osservazioni, pari all'1%. Comunque, ciò deve essere preso in considerazione 
#nelle successive fasi di modellazione o raggruppamento delle classi.

# ==============================================================================
#2) CB_PERSON_CRED_HIST_LENGHT
# ==============================================================================

# Mostra minimo, massimo, media e i percentili (25%, 50%, 75%)
print(df['cb_person_cred_hist_length'].describe())
#Nessun cliente ha meno di 2 anni di storia creditizia nel dataset.
#Il 50% dei clienti (la mediana) ha tra i 2 e i 4 anni di storia. 
#Ben il 75% ha 8 anni o meno. Il valore massimo è ben 30 anni. Questo significa 
#che tra gli 8 e i 30 anni c'è solo il 25% dei dati. Quindi dividiamo le classi per:
#Classe 1 (Da 2 a 3 anni): Corrisponde al primo 25% dei dati (i profili più recenti).
#Classe 2 (Da 4 a 5 anni): Copre la fascia centrale-bassa, dove il rischio solitamente 
#inizia a scendere.
#Classe 3 (Da 6 a 8 anni): Copre il terzo quartile fino alla soglia degli 8 anni.
#Classe 4 (Oltre gli 8 anni, fino a 30): Raggruppa tutti i profili storici e 
#senior (l'ultimo 25% dei dati).

# Definizione dei bin basata sui quartili effettivi: [2, 4), [4, 6), [6, 9), [9, 31)
cred_hist_bins = [2, 4, 6, 9, 31]
cred_hist_labels = ['2-3 anni', '4-5 anni', '6-8 anni', '9+ anni']
df["cred_hist_band"] = pd.cut(
    df["cb_person_cred_hist_length"],
    bins=cred_hist_bins,
    labels=cred_hist_labels,
    right=False)

# Calcolo aggregato del default rate per le nuove classi
cred_hist_analysis = (
    df.groupby("cred_hist_band", observed=True)["loan_status"]
      .agg(
          observations="size",
          defaults="sum",
          default_rate="mean"
      )
      .assign(
          default_rate=lambda x: (x["default_rate"] * 100).round(2),
          non_defaults=lambda x: x["observations"] - x["defaults"]
      )
      .reset_index())

print(tabulate(cred_hist_analysis,headers=[
            "Storico Creditizio",
            "Osservazioni",
            "Default",
            "Tasso Default (%)",
            "Non Default",],
        tablefmt="fancy_grid",  # Linee continue ed eleganti
        showindex=False,
        colalign=("left", "right", "right", "right", "right"),))
#2-3 anni default rate = 23.03%
#4-5 anni default rate = 21.96%
#6-8 anni default rate = 20.71%
#>= 9 anni defaukt rate = 20.77%
#La relazione tra il default rate e le classi di esperienza creditizia è quasi 
#perfettamente monotona.
#Il default rate maggiore si registra nella classe con pochi anni di esperienza 
#creditizia (2-3 anni, pari al 23.03%). Il valore scende poi progressivamente fino al 
#20.71% per la classe del terzo quartile (6-8 anni). Infine, si osserva un lievissimo 
#incremento (20.77%) per la classe con maggiore esperienza creditizia (>= 9 anni).

"""
il pattern non è identico tra le due variabili, anche se sono fortemente correlate tra 
loro (0.88). person_age mostra un'inversione netta e marcata negli over 50 (+5 punti 
percentuali rispetto al minimo), mentre cb_person_cred_hist_length è quasi monotona. 
Il rimbalzo finale è molto contenuto e potrebbe non rappresentare una differenza 
sostanziale; la sua stabilità dovrà essere verificata nelle fasi successive.
Questo è un indizio prezioso per la decisione che faremo dopo il binning WoE. 
La diversa relazione osservata con il target suggerisce che le due variabili 
potrebbero contenere informazione complementare. La decisione sull'inclusione congiunta 
sarà presa successivamente sulla base di WoE, Information Value, correlazione 
tra variabili trasformate e contributo incrementale al modello.

"""
# ==============================================================================
#3) PERSON INCOME 
# ==============================================================================

income_description = (df["person_income"].describe(
          percentiles=[
              0.01,
              0.05,
              0.10,
              0.25,
              0.50,
              0.75,
              0.90,
              0.95,
              0.99]).round(2))

print(income_description)
# min         4000.00
# 1%         14400.00
# 5%         22915.20
# 10%        28600.00
# 25%        38500.00
# 50%        55000.00
# 75%        79200.00
# 90%       110004.00
# 95%       138000.00
# 99%       225000.00
# max      2039784.00
# Dal min (4.000) al 75% (79.200) la crescita è graduale, mentre dal 90% 
# (110.004) al max (2.039.784) si nota una coda lunghissima con valori estremi (forte 
#asimmetria a destra). Un reddito alto non significa necessariamente un valore da 
#eliminare la domanda da fare è come raggruppiamo i valori

#analizziamo il default rate in based ai quintili del reddito
df["income_band"] = pd.qcut(
    df["person_income"],
    q=5,
    duplicates="drop")

income_analysis = (
    df.groupby("income_band", observed=True)["loan_status"]
      .agg(
          observations="size",
          defaults="sum",
          default_rate="mean"
      )
      .assign(
          default_rate=lambda x: (x["default_rate"] * 100).round(2),
          non_defaults=lambda x: x["observations"] - x["defaults"]
      )
      .reset_index())

print(tabulate(income_analysis,headers=[
            "Fascia di Reddito (Quintili)",
            "Osservazioni",
            "Default",
            "Tasso Default (%)",
            "Non Default",],
        tablefmt="fancy_grid",  # Linee continue ed eleganti
        showindex=False,
        colalign=("left", "right", "right", "right", "right"),))
#    income_band        observations  defaults  default_rate  non_defaults
# 0  (3999.999, 35000.0]        6591      2855         43.32          3736
# 1   (35000.0, 49000.0]        6508      1532         23.54          4976
# 2   (49000.0, 63000.0]        6366      1162         18.25          5204
# 3   (63000.0, 86000.0]        6484       947         14.61          5537
# 4 (86000.0, 2039784.0]        6460       592          9.16          5868
#person_income mostra una relazione monotona e fortemente decrescente con il 
#rischio di default: all'aumentare del reddito, il Default Rate diminuisce 
#progressivamente in tutte le classi considerate. person_income mostra un forte potere 
#discriminante univariato e una relazione monotona con il target.

# Ampiezza (range) di ciascun quintile
# Calcolo di min, max e count per ciascuna fascia di reddito
income_range_analysis = (
    df.groupby("income_band", observed=True)["person_income"]
    .agg(min_income="min", max_income="max", count="count")
    .reset_index())

print(
    tabulate(
        income_range_analysis,
        headers=["Fascia di Reddito (Quintili)", "Min", "Max", "Conteggio"],
        tablefmt="fancy_grid",  # Linee continue ed eleganti
        showindex=False,
        colalign=("left", "right", "right", "right"),))
#                              min      max  count
# income_band                                     
# (3999.999, 35000.0]         4000    35000   6591
# (35000.0, 49000.0]         35004    49000   6508
# (49000.0, 63000.0]         49008    63000   6366
# (63000.0, 86000.0]         63096    86000   6484
# (86000.0, 2039784.0]       86004  2039784   6460
# Il primo bin copre un range di 31.000 (4.000-35.000), mentre l'ultimo copre un 
# range di quasi 2 milioni (86.000-2.039.784). I quintili danno numerosità 
# uguale ma range economico fortemente diseguale.

# ==============================================================================
# 4) PERSON EMP LENGTH
# ==============================================================================
print(df['person_emp_length'].describe().round(2))
# count    31522.00
# mean         4.78
# std          4.04
# min          0.00
# 25%          2.00
# 50%          4.00
# 75%          7.00
# max         41.00
#il 50% dei soggetti hanno 4 anni o meno di esperienza lavorativa. il Min è zero 
#con soggetti senza alcuna esperienza lavorativa e il volore max è 41 anni,
#un valore plausibile rispetto ai 123 anni che c'era prima.

#FACCIAMO ORA I QUINTILI
df["emp_length_band"] = pd.qcut(
    df["person_emp_length"],
    q=5,
    duplicates="drop")

emp_length_analysis = (
    df.groupby("emp_length_band", observed=True)["loan_status"]
      .agg(
          observations="size",
          defaults="sum",
          default_rate="mean"
      )
      .assign(
          default_rate=lambda x: (x["default_rate"] * 100).round(2),
          non_defaults=lambda x: x["observations"] - x["defaults"]
      )
      .reset_index())
print(tabulate(emp_length_analysis,headers=[
            "Anni di Impiego (Quintili)",
            "Osservazioni",
            "Default",
            "Tasso Default (%)",
            "Non Default",],
        tablefmt="fancy_grid",  # Linee continue ed eleganti
        showindex=False,
        colalign=("left", "right", "right", "right", "right"),))

#   emp_length_band  observations  defaults  default_rate  non_defaults
# 0   (-0.001, 1.0]          6983      1946         27.87          5037
# 1      (1.0, 3.0]          7273      1682         23.13          5591
# 2      (3.0, 5.0]          5787      1156         19.98          4631
# 3      (5.0, 8.0]          6513      1189         18.26          5324
# 4     (8.0, 41.0]          4966       834         16.79          4132
#vediamo come il tasso di default abbia un relazione inversa rispetto agli anni
#di esperienza.

# ==============================================================================
# 5) LOAN AMNT
# ==============================================================================
loan_amnt_description = (
    df["loan_amnt"]
      .describe(percentiles=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
      .round(2))
print(loan_amnt_description)
# count    32409.00
# mean      9592.49
# std       6320.89
# min        500.00
# 1%        1000.00
# 5%        2000.00
# 10%       3000.00
# 25%       5000.00
# 50%       8000.00
# 75%      12250.00
# 90%      19000.00
# 95%      24000.00
# 99%      29792.00
# max      35000.00
#vediamo che la distribuzione è più mantenuta, infatti vediamo che il rapporto tra max 
#e 99°: qui è 35.000 vs 29.792 (rapporto di 1.17), suggerendo l'assenza di una coda
#lunghissima, perché gli importi di prestito hanno un tetto massimo imposto dalla 
#piattaforma (35.000). Skewness moderata (mean 9.592 vs mediana 8.000, quindi una 
#leggera coda a destra.

df["loan_amnt_band"] = pd.qcut(
    df["loan_amnt"],
    q=5,
    duplicates="drop")

loan_amnt_analysis = (
    df.groupby("loan_amnt_band", observed=True)["loan_status"]
      .agg(
          observations="size",
          defaults="sum",
          default_rate="mean")
      .assign(
          default_rate=lambda x: (x["default_rate"] * 100).round(2),
          non_defaults=lambda x: x["observations"] - x["defaults"]
      ).reset_index())
print(tabulate(loan_amnt_analysis,headers=[
            "Importo del Prestito (Quintili)",
            "Osservazioni",
            "Default",
            "Tasso Default (%)",
            "Non Default",],
        tablefmt="fancy_grid",  # Linee continue ed eleganti
        showindex=False,
        colalign=("left", "right", "right", "right", "right"),))
#        loan_amnt_band  observations  defaults  default_rate  non_defaults
# 0   (499.999, 4400.0]          6502      1365         20.99          5137
# 1    (4400.0, 6780.0]          6462      1119         17.32          5343
# 2   (6780.0, 10000.0]          8446      1608         19.04          6838
# 3  (10000.0, 14500.0]          4533       993         21.91          3540
# 4  (14500.0, 35000.0]          6466      2003         30.98          4463
#LA relazione non è monotona, infatti vediamo che il tasso di default presenta un
#andamento a U, in cui il tasso di default scende prima dal 21% al 17% per i primi
#due quintili, poi inizia ad aumentare fino a salire al 31% per importi di prestiti 
#da 14500 a 35000. Durante il binning definitivo si valuterà se mantenere 
#questa concavità (che ha una motivazione di business reale) o se 
#accorpare/riformulare le classi.

# ==============================================================================
# 6) LOAN PERCENT INCOME
# ==============================================================================
loan_pct_description = (
    df["loan_percent_income"]
      .describe(percentiles=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
      .round(2))
print(loan_pct_description)
# count    32409.00
# mean         0.17
# std          0.11
# min          0.00
# 1%           0.02
# 5%           0.04
# 10%          0.05
# 25%          0.09
# 50%          0.15
# 75%          0.23
# 90%          0.32
# 95%          0.38
# 99%          0.50
# max          0.83
#Nessun valore anomalo — range 0-0.83, coerente con l'interpretazione di 
#rapporto rata/reddito (nessuno oltre 1, quindi nessun caso "impossibile" tipo 
#rata superiore al reddito annuo intero, il che sarebbe stato un segnale di 
#errore o di un caso limite da approfondire).
#Distribuzione ragionevole: mediana 0.15 (15% del reddito destinato alla 
#rata), coda a destra contenuta ma presente (dal 95° al max: 0.38 -> 0.83, 
#quindi un piccolo gruppo di clienti molto esposti).

df["loan_pct_band"] = pd.qcut(
    df["loan_percent_income"],
    q=5,
    duplicates="drop")

loan_pct_analysis = (
    df.groupby("loan_pct_band", observed=True)["loan_status"]
      .agg(
          observations="size",
          defaults="sum",
          default_rate="mean")
      .assign(
          default_rate=lambda x: (x["default_rate"] * 100).round(2),
          non_defaults=lambda x: x["observations"] - x["defaults"])
      .reset_index())
print(tabulate(loan_pct_analysis,headers=[
            "Rapporto Prestito/Reddito (Quintili)",
            "Osservazioni",
            "Default",
            "Tasso Default (%)",
            "Non Default",],
        tablefmt="fancy_grid",  # Linee continue ed eleganti
        showindex=False,
        colalign=("left", "right", "right", "right", "right"),))
#    loan_pct_band      bservations  defaults  default_rate  non_defaults
# 0  (-0.001, 0.08]          7532       863     11.46       6669
# 1    (0.08, 0.12]          5557       693     12.47       4864
# 2    (0.12, 0.18]          7297      1107     15.17       6190
# 3    (0.18, 0.25]          5775      1110     19.22       4665
# 4    (0.25, 0.83]          6248      3315     53.06       2933
#LA relazione è monotona crescente, dove il tasso di default cresce all'aumentare 
#del rapporto tra ratae e reddito. Particolare attenzione è l'ultimo quintile dove 
#presenta un tasso di default è pari al 50% ma c'è una differenza del rapporto 
#da 25% all'83%. Questo significa che dentro quell'unico bin potrebbero 
#nascondersi rischi molto diversi tra loro: un cliente con rapporto 0.26 e 
#uno con rapporto 0.80 vengono trattati come "uguali" nel groupby, ma probabilmente non 
#lo sono affatto in termini di rischio reale.

"""
================================================================================
SINTESI FINALE - EXPLORATORY DATA ANALYSIS (EDA)
================================================================================

1) TARGET
   La variabile loan_status presenta un tasso di default campionario del 21.8%,
   distribuzione sufficientemente bilanciata da non richiedere tecniche di
   resampling (SMOTE o simili), il cui utilizzo altererebbe la calibrazione
   naturale della PD, elemento critico in ottica di validazione regolamentare.

2) VARIABILI NUMERICHE - GERARCHIA DI POTERE PREDITTIVO
   L'analisi combinata di correlazione lineare (Pearson) e default rate per
   bin (quintili) rivela un quadro più ricco di quanto la sola correlazione
   suggerisca:

   - Fortissimo potere predittivo, relazione monotona e lineare:
     * loan_percent_income (corr. 0.38): il rischio cresce da 11.46% a 53.06%
       tra il primo e l'ultimo quintile ed emerge come la feature numerica 
       con il pattern univariato più marcato in questa fase esplorativa.
     
     * person_income (corr. -0.17): relazione monotona decrescente,
       rischio da 43.32% (quintile più povero) a 9.16% (più ricco).

   - Potere predittivo moderato, relazione monotona:
     * person_emp_length (corr. -0.09): rischio da 27.87% a 16.79%
       lungo i quintili, nonostante la correlazione lineare debole.

   - Potere predittivo nascosto da relazioni NON lineari
     (correlazione lineare vicina a zero, ma pattern chiaro nei bin):
     * person_age (corr. -0.02): andamento a U, minimo nella fascia 30-34
       (20.05%), risalita marcata negli over 50 (25.37%, su campione
       ridotto - 1% della popolazione, da trattare con cautela).
     * cb_person_cred_hist_length (corr. -0.02): quasi monotona
       decrescente (23.03% -> 20.71%), pattern diverso da person_age
       nonostante la fortissima collinearità reciproca (corr. 0.88) -
       segnale che le due variabili potrebbero portare informazione
       parzialmente complementare, da verificare con l'IV in Fase 3.
     * loan_amnt (corr. 0.11): andamento a U, minimo nella fascia
       4.400-6.780 (17.32%), risalita marcata per importi elevati
       (30.98% sull'ultimo quintile).

   IMPLICAZIONE METODOLOGICA: questa analisi conferma la necessità di un
   binning supervisionato (WoE) per tutte le feature numeriche, non solo
   per quelle con correlazione lineare debole - la correlazione di Pearson
   da sola sarebbe stata un criterio di selezione fuorviante e avrebbe
   rischiato di scartare variabili con reale potere predittivo non lineare.

3) VARIABILI CATEGORICHE
   - person_home_ownership: forte indicatore di stabilità patrimoniale
     (RENT/OTHER ~31% default vs OWN 7.5%, MORTGAGE 12.6%). Categoria
     OTHER (0.33% popolazione) accorpata a RENT per bassa numerosità e
     comportamento di rischio quasi identico.
   - loan_intent: DEBTCONSOLIDATION, MEDICAL, HOMEIMPROVEMENT più
     rischiosi (26-29%); VENTURE, EDUCATION più virtuosi (15-17%).
   - cb_person_default_on_file mostra una marcata separazione univariata del 
     rischio, da quantificare successivamente tramite Information Value.

4) VARIABILI ESCLUSE PER LEAKAGE (colonne di servizio)
   - loan_grade: output di un modello di rischio esterno preesistente.
   - loan_int_rate: relazione quasi meccanica con loan_grade (media
     monotona 7.33% -> 20.25% attraverso le classi, std contenuta
     dentro ogni classe) - stesso trattamento di loan_grade per
     coerenza metodologica.
   Entrambe mantenute nel dataset per analisi di benchmark successive,
   escluse dal set di training.

5) LIMITI NOTI, DA GESTIRE NELLE FASI SUCCESSIVE
   - I quintili usati in questa fase garantiscono numerosità uguale per
     bin, non necessariamente il taglio a massimo potere informativo
     (es. loan_percent_income: l'ultimo quintile copre un range 0.25-0.83,
     probabilmente eterogeneo al suo interno).
   - Per le variabili con pattern a U (person_age, loan_amnt) il binning
     ottimale dovrà gestire esplicitamente la non-monotonia.
   - La collinearità person_age / cb_person_cred_hist_length (0.88)
     resta da risolvere in Fase 3 sulla base dell'Information Value,
     non della sola correlazione lineare.

================================================================================
"""
# ==============================================================================
# PULIZIA COLONNE TEMPORANEE DI EDA (bande create solo per analisi esplorativa)
# ==============================================================================
cols_to_drop = [
    "income_band",
    "emp_length_band",
    "loan_amnt_band",
    "loan_pct_band",
    "age_band",
    "cred_hist_band",]

cols_present = [c for c in cols_to_drop if c in df.columns]
df.drop(columns=cols_present, inplace=True)

print(f"Colonne rimosse: {cols_present}")
print(f"Shape df dopo pulizia: {df.shape}")
# Le analisi esplorative precedenti sono state effettuate sull'intero dataset
# con finalità esclusivamente descrittive.
# Nessun cut-off, bin WoE o parametro del modello viene stimato a partire
# da tali analisi.
# A partire dallo split Train/Test, tutte le operazioni che apprendono
# parametri dai dati (imputazione, Optimal Binning, WoE, feature selection
# e stima del modello) vengono effettuate esclusivamente sul Development
# Sample.
# Il Test Set viene mantenuto separato e utilizzato soltanto per la
# validazione finale out-of-sample.

# ==============================================================================
# SPLIT TRAIN E TEST SET
# ==============================================================================

from sklearn.model_selection import train_test_split

FEATURES = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "person_emp_length_missing",
    "loan_intent",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",]

SERVICE_COLS = ["loan_grade", "loan_int_rate"]

TARGET = "loan_status"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,
    stratify=y,
    random_state=42)

print(f"Train set: {X_train.shape[0]} osservazioni ({X_train.shape[0]/len(df):.1%})")
print(f"Test set:  {X_test.shape[0]} osservazioni ({X_test.shape[0]/len(df):.1%})")
print(f"\nDefault rate train: {y_train.mean():.2%}")
print(f"Default rate test:  {y_test.mean():.2%}")
# Train set: 22686 osservazioni (70.0%)
# Test set:  9723 osservazioni (30.0%)
# Default rate train: 21.87%
# Default rate test:  21.87%

X_train = X_train.copy()
X_test = X_test.copy()

#-------------------------------------------------------------------------------
#CALCOLO DELLA MEDIANA SOLO SUL TRAIN PER IMPUTARE I VALORI MANCANTI DI PERSON
#EMP LENGHT
#-------------------------------------------------------------------------------
mediana_emp_length_train = X_train["person_emp_length"].median()
print(f"Mediana calcolata sul train: {mediana_emp_length_train}")
#median è 4.0
#ora utilizziamo la mediana per imputare i valori mancanti sia in X_train sia in X_test:
X_train["person_emp_length"] = X_train["person_emp_length"].fillna(mediana_emp_length_train)
X_test["person_emp_length"] = X_test["person_emp_length"].fillna(mediana_emp_length_train)

print(f"Missing residui in X_train: {X_train['person_emp_length'].isna().sum()}")
print(f"Missing residui in X_test:  {X_test['person_emp_length'].isna().sum()}")
#ora non ci sono più valori mancanti per la variabile PERSON_EMP_LENGHT

# ==============================================================================
# FEATURE ENGINEERING: WEIGHT OF EVIDENCE (WoE) E INFORMATION VALUE (IV)
# ==============================================================================
# COS'E' IL WEIGHT OF EVIDENCE (WoE)
#
# Per ciascun bin di una variabile, il WoE misura quanto quel bin sia
# sovra- o sotto-rappresentato tra i "buoni" (non-default) rispetto ai
# "cattivi" (default), su scala logaritmica:
#
# WoE_i = ln( % non-eventi nel bin_i / % eventi nel bin_i )
#
# dove le percentuali sono calcolate rispetto al totale di non-eventi/eventi
# nell'intero dataset (non rispetto al totale del bin).
#
# Interpretazione del segno:
#   - WoE > 0  -> bin più SICURO della media del portafoglio
#                 (prevalenza di buoni pagatori)
#   - WoE < 0  -> bin più RISCHIOSO della media del portafoglio
#                 (prevalenza di default)
#   - WoE ~ 0  -> bin in linea con il rischio medio del portafoglio
#
# E' concettualmente imparentato con il "default rate per bin" calcolato
# manualmente in fase di EDA, ma espresso su scala logaritmica e centrato
# intorno allo zero, il che lo rende più adatto a un modello lineare.
#
# PERCHE' USARE IL WoE PRIMA DELLA REGRESSIONE LOGISTICA
# --------------------------------------------------------
# 1) Linearizza relazioni non lineari o non monotone (es. person_age,
#    loan_amnt con pattern a U) in una forma compatibile con un modello
#    lineare come la logistic regression.
# 2) Porta tutte le variabili sulla STESSA SCALA numerica, indipendentemente
#    dall'unità di misura originale (anni, dollari, rapporti) -> rende i
#    coefficienti del modello finale direttamente confrontabili in termini
#    di importanza relativa.
# 3) Migliora l'interpretabilità per il business: ogni bin ha un WoE con
#    un significato preciso e comunicabile (es. "i clienti in affitto
#    hanno WoE -0.3, sono sovra-rappresentati tra i default").
#
# COS'E' L'INFORMATION VALUE (IV)
# ---------------------------------
# E' la somma pesata dei WoE di tutti i bin di una variabile: un singolo
# numero che sintetizza il potere predittivo COMPLESSIVO di quella
# variabile rispetto al target. Permette di confrontare e ordinare tutte
# le feature per importanza (es. risolverà la questione ancora aperta
# sulla collinearità tra person_age e cb_person_cred_hist_length, corr. 0.88).
#
# Scala di interpretazione standard (industry practice):
#   IV < 0.02        -> variabile non utile
#   0.02 <= IV < 0.10 -> potere predittivo debole
#   0.10 <= IV < 0.30 -> potere predittivo medio
#   0.30 <= IV < 0.50 -> potere predittivo forte
#   IV >= 0.50        -> SOSPETTO: potere predittivo molto elevato:
#                        richiede approfondimento per verificare eventuali
#                        leakage, circolarità o caratteristiche strutturalmente
#                        molto forti, ma non implica automaticamente un problema.
#
# REGOLA DI NON-LEAKAGE (da rispettare rigorosamente anche qui)
# -----------------------------------------------------------------
# Il binning ottimale e i relativi WoE vanno calcolati SOLO su X_train.
# La stessa mappatura bin -> WoE (già "imparata" sul train) va poi
# applicata, senza ricalcolo, a X_test - identico principio già seguito
# per l'imputazione della mediana di person_emp_length.
# ==============================================================================
from optbinning import OptimalBinning
#----------------------------------------------------------------------------
#PERSON INCOME
#----------------------------------------------------------------------------
# Inizializziamo l'oggetto di binning per person_income
optb_income = OptimalBinning(
    name="person_income",
    dtype="numerical",
    solver="cp")  # solver di default, robusto per la maggior parte dei casi


# IMPORTANTE: il fit avviene SOLO sul train (X_train, y_train)
optb_income.fit(X_train["person_income"], y_train)

# Verifichiamo che il binning sia andato a buon fine
print(f"Stato del binning: {optb_income.status}")
#lo stato del binning è ottimale

# Tabella completa: bin, conteggi, WoE, IV per bin
binning_table_income = optb_income.binning_table.build()
print(tabulate(binning_table_income,
        headers="keys",
        tablefmt="fancy_grid",  # Linee continue ed eleganti
        showindex=True,
        colalign=(
            "left",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",
            "right",),))
#                  Bin       Count   Count (%)  Non-event  Event  Event rate   WoE        IV        JS
# 0       (-inf, 23002.00)   1159   0.051089        425    734    0.633305  -1.819531  0.225523  0.024849
# 1   [23002.00, 34999.50)   3121   0.137574       1897   1224    0.392182  -0.834961  0.116598  0.014166
# 2   [34999.50, 39937.50)   1628   0.071762       1187    441    0.270885  -0.282971  0.006198  0.000772
# 3   [39937.50, 49977.50)   3367   0.148418       2642    725    0.215325   0.020009  0.000059  0.000007
# 4   [49977.50, 59736.00)   3014   0.132857       2395    619    0.205375   0.079922  0.000830  0.000104
# 5   [59736.00, 79993.50)   4775   0.210482       4058    717    0.150157   0.460259  0.038872  0.004817
# 6  [79993.50, 118037.50)   3697   0.162964       3351    346    0.093589   0.997465  0.119033  0.014291
# 7       [118037.50, inf)   1925   0.084854       1769    156    0.081039   1.155203  0.078980  0.009358
# 8                Special      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000
# 9                Missing      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000
# Totals                    22686   1.000000      17724   4962    0.218725             0.586093  0.068364

# person_income presenta un Information Value pari a circa 0.586,
# evidenziando una forte capacità di separazione univariata tra Default
# e Non-Default nel Development Sample.
# L'Event Rate diminuisce complessivamente all'aumentare del reddito,
# coerentemente con l'interpretazione economica della variabile.
# L'elevato IV viene considerato insieme alle successive verifiche
# multivariate e out-of-sample, senza interpretarlo isolatamente come
# garanzia di capacità predittiva stabile.

"""
variabile person income inclusa nel modello
"""
#------------------------------------------------------------------------------
#PERSON AGE
#-----------------------------------------------------------------------------
optb_age = OptimalBinning(
    name="person_age",
    dtype="numerical",
    solver="cp")

optb_age.fit(X_train["person_age"], y_train)
print(f"Stato del binning: {optb_age.status}")
#Stato ottimale
binning_table_age = optb_age.binning_table.build()
print(binning_table_age)

#              Bin          Count  Count (%)  Non-event  Event  Event rate    WoE        IV          JS
# 0        (-inf, 22.50)   3373   0.148682       2490    883    0.261785  -0.236398  0.008857  1.104510e-03
# 1       [22.50, 25.50)   7318   0.322578       5726   1592    0.217546   0.006915  0.000015  1.924538e-06
# 2       [25.50, 28.50)   4548   0.200476       3585    963    0.211741    0.04135  0.000339  4.234485e-05
# 3       [28.50, 29.50)   1161   0.051177        931    230    0.198105   0.125069  0.000772  9.648068e-05
# 4       [29.50, 31.50)   1726   0.076082       1387    339    0.196408   0.135788  0.001349  1.685229e-04
# 5       [31.50, 38.50)   3124   0.137706       2481    643    0.205826   0.077161  0.000802  1.002353e-04
# 6         [38.50, inf)   1436   0.063299       1124    312    0.217270   0.008535  0.000005  5.750106e-07
# 7              Special      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000e+00
# 8              Missing      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000e+00
# Totals                  22686   1.000000      17724   4962    0.218725             0.012139  1.514593e-03


optb_age_v2 = OptimalBinning(
    name="person_age",
    dtype="numerical",
    solver="cp",
    monotonic_trend="valley")  # permette il pattern a U che avevamo trovato in EDA

optb_age_v2.fit(X_train["person_age"], y_train)
print(f"Stato del binning: {optb_age_v2.status}")

binning_table_age_v2 = optb_age_v2.binning_table.build()
print(binning_table_age_v2)
#                Bin       Count  Count (%)  Non-event  Event  Event rate     WoE       IV         JS
# 0        (-inf, 22.50)   3373   0.148682       2490    883    0.261785  -0.236398  0.008857  1.104510e-03
# 1       [22.50, 25.50)   7318   0.322578       5726   1592    0.217546   0.006915  0.000015  1.924538e-06
# 2       [25.50, 28.50)   4548   0.200476       3585    963    0.211741    0.04135  0.000339  4.234485e-05
# 3       [28.50, 29.50)   1161   0.051177        931    230    0.198105   0.125069  0.000772  9.648068e-05
# 4       [29.50, 31.50)   1726   0.076082       1387    339    0.196408   0.135788  0.001349  1.685229e-04
# 5       [31.50, 38.50)   3124   0.137706       2481    643    0.205826   0.077161  0.000802  1.002353e-04
# 6         [38.50, inf)   1436   0.063299       1124    312    0.217270   0.008535  0.000005  5.750106e-07
# 7              Special      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000e+00
# 8              Missing      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000e+00
# Totals                  22686   1.000000      17724   4962    0.218725             0.012139  1.514593e-03

#L'algoritmo di Optimal Binning (solver "cp" standard) individua autonomamente
#un andamento del rischio non monotono con forma a "U" (valle). Il tasso di
#default parte da un massimo del 26.18% tra i giovanissimi (< 22.5 anni), 
#decresce fino al minimo del 19.64% nella fascia 29.5-31.5 anni, e tende a 
#risalire leggermente attorno al 21.73% per i soggetti over 38.5 anni. Impostando 
#esplicitamente `monotonic_trend="valley"` per formalizzare il pattern a U osservato 
#in EDA, si ottiene una tabella di binning e un IV assolutamente IDENTICI al 
#modello standard (IV = 0.0121). Questo conferma che l'algoritmo non vincolato aveva 
#già raggiunto l'ottimo globale strutturale del campione.
#Con un IV pari a 0.0121 (< 0.02, soglia di Siddiqi "Useless"), la variabile non 
#apporta un reale contributo discriminativo. Presenta un coefficiente di correlazione 
#pari a 0.88 con la lunghezza della storia creditizia (`cb_person_cred_hist_length`).
"""
person_age ESCLUSA dalle feature del modello per IV insufficiente
# (0.0131 < 0.02). Nota metodologica: la variabile sarebbe stata comunque
# problematica per l'elevata collinearità con cb_person_cred_hist_length
# (corr. Pearson 0.88), ma l'esclusione è motivata primariamente e sufficiente-
# mente dal basso potere predittivo, indipendentemente dalla questione
# collinearità.
"""
#-----------------------------------------------------------------------------
#CB_PERSON_CRED_HIST_LENGHT
#-----------------------------------------------------------------------------
optb_cred_hist = OptimalBinning(
    name="cb_person_cred_hist_length",
    dtype="numerical",
    solver="cp")

optb_cred_hist.fit(X_train["cb_person_cred_hist_length"], y_train)
print(f"Stato del binning: {optb_cred_hist.status}")
#lo stato è ottimale

binning_table_cred_hist = optb_cred_hist.binning_table.build()
print(binning_table_cred_hist)
#              Bin         Count  Count (%)  Non-event  Event  Event rate    WoE        IV        JS
# 0         (-inf, 2.50)   4187   0.184563       3190    997    0.238118  -0.110085  0.002306  0.000288
# 1         [2.50, 4.50)   8241   0.363264       6409   1832    0.222303  -0.020816  0.000158  0.000020
# 2         [4.50, 5.50)   1325   0.058406       1060    265    0.200000   0.113184  0.000724  0.000090
# 3         [5.50, 7.50)   2626   0.115754       2091    535    0.203732    0.09002  0.000914  0.000114
# 4        [7.50, 10.50)   3918   0.172706       3092    826    0.210822   0.046868  0.000374  0.000047
# 5         [10.50, inf)   2389   0.105307       1882    507    0.212223   0.038469  0.000154  0.000019
# 6              Special      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000
# 7              Missing      0   0.000000          0      0    0.000000        0.0  0.000000  0.000000
# Totals                  22686   1.000000      17724   4962    0.218725             0.004631  0.000579
#La variabile cb_person_cred_hist_lenght presenta un basso valore predittivo con un
#IV pari a 0.0046 (più basso ancora di person_age) inferiore al valore
#"Useless" di Siddiqi (0.02). Tasso di default è non monotono e a forma di valle 
#(23.8% -> min 20.0% a 4.5-5.5 anni -> risale al 21.2% over 10.5 anni). Verifichiamo
#anche qui il WoE inserendo valley, per vedere se, formalizzando quella U, l'algoritmo 
#riesce a recuperare un po' di IV

optb_cred_hist_v2 = OptimalBinning(
    name="cb_person_cred_hist_length",
    dtype="numerical",
    solver="cp",
    monotonic_trend="valley")

optb_cred_hist_v2.fit(X_train["cb_person_cred_hist_length"], y_train)
print(f"Stato del binning: {optb_cred_hist_v2.status}")
#lo stato è ottimale

binning_table_cred_hist_v2 = optb_cred_hist_v2.binning_table.build()
print(binning_table_cred_hist_v2)
#                 Bin     Count     Count (%)    Non-event    Event    Event rate     WoE         IV         JS
# 0        (-inf, 2.50)   4187      0.184563         3190      997      0.238118   -0.110085   0.002306   0.000288
# 1        [2.50, 4.50)   8241      0.363264         6409     1832      0.222303   -0.020816   0.000158   0.000020
# 2        [4.50, 5.50)   1325      0.058406         1060      265      0.200000    0.113184   0.000724   0.000090
# 3        [5.50, 7.50)   2626      0.115754         2091      535      0.203732    0.090020   0.000914   0.000114
# 4       [7.50, 10.50)   3918      0.172706         3092      826      0.210822    0.046868   0.000374   0.000047
# 5        [10.50, inf)   2389      0.105307         1882      507      0.212223    0.038469   0.000154   0.000019
# 6             Special      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 7             Missing      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                 22686      1.000000        17724     4962      0.218725               0.004631   0.000579
#cb_person_cred_hist_length presenta un Information Value pari a 0.0046.
#Anche imponendo monotonic_trend="valley" il risultato rimane invariato.
"""
cb_person_cred_hist_length ESCLUSA dalle feature per IV
insufficiente. Questo risolve definitivamente, e senza necessità di una
scelta arbitraria, la questione di collinearità con person_age (corr. 0.88)
sollevata in EDA: entrambe le variabili risultano avere basso potere
predittivo indipendentemente l'una dall'altra.
"""

#-----------------------------------------------------------------------------
#PERSON EMP LENGHT
#-----------------------------------------------------------------------------
optb_emp_length = OptimalBinning(
    name="person_emp_length",
    dtype="numerical",
    solver="cp")

optb_emp_length.fit(X_train["person_emp_length"], y_train)
print(f"Stato del binning: {optb_emp_length.status}")
#lo stato è ottimale

binning_table_emp_length = optb_emp_length.binning_table.build()
print(binning_table_emp_length)
#             Bin         Count     Count (%)     Non-event    Event   Event rate     WoE         IV         JS
# 0        (-inf, 0.50)   2813      0.123997         2020      793      0.281905   -0.338081   0.015499   0.001928
# 1        [0.50, 1.50)   2035      0.089703         1486      549      0.269779   -0.277366   0.007433   0.000926
# 2        [1.50, 2.50)   2656      0.117077         1982      674      0.253765   -0.194479   0.004669   0.000583
# 3        [2.50, 4.50)   5046      0.222428         3917     1129      0.223742   -0.029117   0.000190   0.000024
# 4        [4.50, 7.50)   5422      0.239002         4406     1016      0.187385    0.193983   0.008503   0.001061
# 5        [7.50, 9.50)   2170      0.095654         1780      390      0.179724    0.245111   0.005351   0.000667
# 6         [9.50, inf)   2544      0.112140         2133      411      0.161557    0.373581   0.014015   0.001742
# 7             Special      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 8             Missing      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                 22686      1.000000        17724     4962      0.218725               0.055661   0.006931
#La variabile person_emp_length presenta un IV pari a 0.0557, che rientra nella
#fascia "Debole" (0.02-0.10) secondo la scala di Siddiqi - un contributo reale,
#ben distante dallo zero visto con età e storia creditizia.
#Il pattern è perfettamente monotono decrescente: il default rate diminuisce
#progressivamente all'aumentare degli anni di anzianità lavorativa (28.19% nel
#bin più basso -> 16.16% nel bin più alto), coerente con quanto già osservato
#nei quintili manuali in fase di EDA, senza necessità di alcun vincolo di forma.
"""
DECISIONE: person_emp_length resta tra le feature, con IV = 0.0557.
"""
#-----------------------------------------------------------------------------
#LOAN AMOUNT
#-----------------------------------------------------------------------------
optb_loan_amnt = OptimalBinning(
    name="loan_amnt",
    dtype="numerical",
    solver="cp")

optb_loan_amnt.fit(X_train["loan_amnt"], y_train)
print(f"Stato del binning: {optb_loan_amnt.status}")
#lo stato è ottimale

binning_table_loan_amnt = optb_loan_amnt.binning_table.build()
print(binning_table_loan_amnt)
#              Bin            Count     Count (%)    Non-event    Event    Event rate      WoE         IV         JS
# 0         (-inf, 3475.00)   2981      0.131403         2333      648      0.217377    0.007909   0.000008   0.000001
# 1      [3475.00, 4762.50)   1851      0.081592         1471      380      0.205294    0.080416   0.000516   0.000064
# 2      [4762.50, 5087.50)   1755      0.077360         1426      329      0.187464    0.193460   0.002738   0.000342
# 3      [5087.50, 6262.50)   1968      0.086750         1649      319      0.162093    0.369622   0.010626   0.001321
# 4      [6262.50, 7375.00)   1506      0.066385         1284      222      0.147410    0.481947   0.013352   0.001653
# 5      [7375.00, 8262.50)   1613      0.071101         1321      292      0.181029    0.236280   0.003706   0.000462
# 6     [8262.50, 10587.50)   3421      0.150798         2740      681      0.199065    0.119040   0.002065   0.000258
# 7    [10587.50, 12837.50)   2138      0.094243         1693      445      0.208138    0.063072   0.000368   0.000046
# 8    [12837.50, 18087.50)   3090      0.136207         2251      839      0.271521   -0.286192   0.012044   0.001500
# 9    [18087.50, 22225.00)   1141      0.050295          769      372      0.326030   -0.546914   0.017273   0.002133
# 10        [22225.00, inf)   1222      0.053866          787      435      0.355974   -0.680229   0.029429   0.003609
# 11                Special      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 12                Missing      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                 22686      1.000000        17724     4962      0.218725               0.092125   0.011389
#La variabile loan_amnt presenta un IV pari a 0.0921, rientrando nella fascia di
#potere predittivo "Debole" (0.02 <= IV < 0.10) secondo la scala di Siddiqi.
#La relazione con il target NON è monotona: il binning ottimale (ottenuto SENZA
#vincoli di forma espliciti - a differenza di person_age, qui l'algoritmo ha
#scelto autonomamente un pattern a U, segno di un segnale sufficientemente forte
#da non richiedere forzature) evidenzia tre fasce di rischio:
#- Micro importi (< 3.475): default rate 21.74%, profilo creditizio marginale
#- Importi medi (5.000-8.000): fascia di minimo rischio (14.7%-18.1%),
#  cliente "solido"
#- Importi elevati (> 18.000): forte impennata (32.6%-35.6%), legata
#  all'aumento dell'esposizione e dell'onere di rimborso (Debt Burden)
"""
DECISIONE: loan_amnt resta tra le feature, con IV = 0.0921 (potere predittivo
debole ma reale, pattern a U economicamente coerente e statisticamente robusto).
"""
#-----------------------------------------------------------------------------
#LOAN PERCENT INCOME
#-----------------------------------------------------------------------------
optb_percent_income = OptimalBinning(
    name="loan_percent_income", dtype="numerical", solver="cp")

optb_percent_income.fit(X_train["loan_percent_income"], y_train)
print(f"Stato del binning: {optb_percent_income.status}")
#stato ottimale

binning_table_percent_income = optb_percent_income.binning_table.build()
print(binning_table_percent_income)
#                 Bin      Count     Count (%)    Non-event    Event    Event rate     WoE         IV         JS
# 0         (-inf, 0.05)   2367      0.104337         2136      231      0.097592    0.951162   0.070349   0.008476
# 1         [0.05, 0.07)   1861      0.082033         1652      209      0.112305    0.794297   0.040578   0.004943
# 2         [0.07, 0.13)   5945      0.262056         5183      762      0.128175    0.644082   0.089438   0.010990
# 3         [0.13, 0.16)   1774      0.078198         1521      253      0.142616    0.520623   0.018132   0.002241
# 4         [0.16, 0.18)   1632      0.071939         1348      284      0.174020    0.284292   0.005350   0.000667
# 5         [0.18, 0.20)   2095      0.092348         1706      389      0.185680    0.205217   0.003665   0.000457
# 6         [0.20, 0.25)   2637      0.116239         2123      514      0.194918    0.145251   0.002352   0.000294
# 7         [0.25, 0.31)   1722      0.075906         1270      452      0.262485   -0.240021   0.004666   0.000582
# 8         [0.31, 0.38)   1459      0.064313          455     1004      0.688143   -2.064561   0.364738   0.038904
# 9          [0.38, inf)   1194      0.052632          330      864      0.723618   -2.235591   0.347644   0.036197
# 10             Special      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 11             Missing      0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                 22686      1.000000        17724     4962      0.218725               0.946913   0.103752

# loan_percent_income presenta un Information Value pari a circa 0.947,
# il valore più elevato tra le feature candidate.
# L'Event Rate mostra una relazione fortemente crescente con la variabile,
# passando dal 9.76% nel bin inferiore al 72.36% nei valori più elevati.
# Un IV di questa entità richiede particolare attenzione, poiché valori molto
# elevati possono derivare da una forte capacità discriminante ma, in alcuni
# contesti, possono anche segnalare leakage o variabili che incorporano
# informazioni particolarmente vicine alla definizione del target.
# Nel presente dataset loan_percent_income rappresenta il rapporto tra
# l'importo del prestito e il reddito del richiedente ed è quindi una
# caratteristica strutturalmente collegata a loan_amnt e person_income.
# Non emergono elementi che indichino direttamente un'informazione
# post-evento; tuttavia, dato l'elevato IV e la natura derivata della
# variabile, la sua inclusione viene mantenuta sotto controllo nelle
# successive analisi di multicollinearità, stabilità e performance
# out-of-sample.

# Verifica se loan_percent_income è derivata matematicamente da loan_amnt/person_income
check = (df["loan_amnt"] / df["person_income"] - df["loan_percent_income"]).abs()
print(check.describe())
#Le differenze non sono esattamente zero, ma sono molto piccole: mediana 0.0025, 
#media 0.0028, massimo 0.093. Questo significa che loan_percent_income non è una copia 
#esatta e perfetta di loan_amnt / person_income. Ma la relazione è comunque fortissima 
#e quasi deterministica

"""
Mantenere temporaneamente per la selezione iniziale, ma monitorare il VIF 
(Variance Inflation Factor) e la stabilità dei beta nel modello finale.
"""
#-----------------------------------------------------------------------------
# PERSON_HOME_OWNERSHIP (categorica)
# -----------------------------------------------------------------------------
optb_home = OptimalBinning(
    name="person_home_ownership", dtype="categorical", solver="mip")

# Fit esclusivamente sul Train Set
optb_home.fit(X_train["person_home_ownership"], y_train)
print(f"Stato del binning: {optb_home.status}")
#lo stato è ottimale

binning_table_home = optb_home.binning_table.build()
print(binning_table_home)
#               Bin       Count     Count (%)    Non-event    Event    Event rate     WoE         IV         JS
# 0             [OWN]     1784      0.078639         1647      137      0.076794    1.213619   0.079268   0.009342
# 1        [MORTGAGE]     9401      0.414397         8226     1175      0.124987    0.672921   0.152966   0.018768
# 2     [RENT, OTHER]    11501      0.506965         7851     3650      0.317364   -0.507197   0.148422   0.018356
# 3           Special        0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 4           Missing        0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                 22686      1.000000        17724     4962      0.218725               0.380656   0.046466
#La variabile person home ownership presenta un IV pari a 0,38 rientrando 
#nella fascia tra $0,30$ e $0,50$, classificando la variabile come fortemente predittiva.
#Il Default Rate mostra una chiara separazione tra i gruppi individuati
#dal binning, con rischio osservato inferiore per OWN, intermedio per
#MORTGAGE e superiore per RENT/OTHER.
"""
La variabile viene mantenuta nel set finale per il training del modello.
"""
#-----------------------------------------------------------------------------
# LOAN_INTENT (categoria)
# -----------------------------------------------------------------------------
optb_intent = OptimalBinning(
    name="loan_intent",
    dtype="categorical",
    solver="mip")

# Fit e generazione della tabella WoE / IV
optb_intent.fit(X_train["loan_intent"], y_train)
print(f"Stato del binning: {optb_intent.status}")
#lo stato è ottimale

binning_table_intent = optb_intent.binning_table.build()
print(binning_table_intent)
#                Bin       Count       Count (%)    Non-event    Event    Event rate    WoE         IV         JS
# 0           [VENTURE]     3977      0.175306         3374      603      0.151622    0.448826   0.030897   0.003830
# 1           [EDUCATION]   4540      0.200123         3756      784      0.172687    0.293590   0.015829   0.001972
# 2            [PERSONAL]   3849      0.169664         3092      757      0.196674    0.134099   0.002936   0.000367
# 3     [HOMEIMPROVEMENT]   2514      0.110817         1846      668      0.265712   -0.256623   0.007819   0.000975
# 4           [MEDICAL]     4186      0.184519         3064     1122      0.268036   -0.268502   0.014297   0.001782
# 5   [DEBTCONSOLIDATION]   3620      0.159570         2592     1028      0.283978   -0.348296   0.021222   0.002639
# 6             Special      0        0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 7             Missing      0        0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                 22686        1.000000        17724     4962      0.218725               0.093000   0.011564
#La variabile loan intent presenta un IV pari a 0.09 rientrando nella fascia tra 0,02 
#e 0,10, classificando la variabile come avente potere predittivo medio-debole, 
#ma sufficiente per il modello. Le categorie mostrano una graduale differenziazione 
#del rischio, passando da finalità relativamente meno rischiose come VENTURE ed 
#EDUCATION a finalità con maggiore incidenza di default come MEDICAL e DEBTCONSOLIDATION.
"""
La variabile loan_intent apporta informazione utile per la modellazione e viene mantenuta.
"""
#------------------------------------------------------------------------------
# CB_PERSON_DEFAULT_ON_FILE (Categorica)
# -----------------------------------------------------------------------------
optb_default = OptimalBinning(
    name="cb_person_default_on_file",
    dtype="categorical",
    solver="mip")

# Fit e generazione della tabella WoE / IV
optb_default.fit(X_train["cb_person_default_on_file"], y_train)
print(f"Stato del binning: {optb_default.status}")
#lo stato è ottimale

binning_table_default = optb_default.binning_table.build()
print(binning_table_default)
#                   Bin   Count     Count (%)    Non-event    Event    Event rate      WoE         IV         JS
# 0                 [N]   18644      0.821828        15194     3450      0.185046    0.209416   0.033919   0.004232
# 1                 [Y]    4042      0.178172         2530     1512      0.374072   -0.758325   0.122827   0.014996
# 2             Special       0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 3             Missing       0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                  22686      1.000000        17724     4962      0.218725               0.156746   0.019228
#L'Information Value (IV) totale è di 0.1567, il che assegna a questa variabile 
#un potere predittivo medio (compreso tra 0.1 e 0.3). Come prevedibile, i clienti 
#che hanno già un default registrato in anagrafica (Y) mostrano un rischio raddoppiato 
#(Event Rate al 37.41% e WoE fortemente negativo) rispetto a chi non ha precedenti 
"""
variabile cb person default rate on file inclusa nel modello
"""
#-----------------------------------------------------------------------------
# PERSON_EMP_LENGTH_MISSING (Binaria)
# -----------------------------------------------------------------------------
optb_emp_missing = OptimalBinning(
    name="person_emp_length_missing",
    dtype="categorical",
    solver="mip")

optb_emp_missing.fit(X_train["person_emp_length_missing"],y_train)
print(f"Stato del binning: {optb_emp_missing.status}")
#lo stato è ottimale

binning_table_emp_missing = optb_emp_missing.binning_table.build()
print(binning_table_emp_missing)
#                  Bin    Count     Count (%)    Non-event    Event    Event rate       WoE         IV         JS
# 0         (-inf, inf)   22686      1.000000        17724     4962      0.218725    0.000000   0.000000   0.000000
# 1             Special       0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# 2             Missing       0      0.000000            0        0      0.000000    0.000000   0.000000   0.000000
# Totals                  22686      1.000000        17724     4962      0.218725               0.000000   0.000000
#L'Information Value (IV) totale è pari 0, il che indica che questa variabile 
#ha un potere predittivo totalmente nullo. Il fatto che OptimalBinning abbia 
#restituito un IV pari a 0 accorpando i bin, significa che, secondo i suoi vincoli 
#predefiniti di minimizzazione del rischio e dimensioni minime dei bin (spesso impostate
#al 5%), l'algoritmo non ha ritenuto statisticamente o operativamente conveniente 
#mantenere la separazione.

#Calcolo dell'IV manualmente
# Dataset temporaneo contenente flag e target
emp_missing_iv = pd.DataFrame({
    "person_emp_length_missing": X_train["person_emp_length_missing"],
    "loan_status": y_train})

# Conteggi per categoria
iv_table = (
    emp_missing_iv
    .groupby("person_emp_length_missing")["loan_status"]
    .agg(
        observations="size",
        events="sum"))

# Non-event = non-default
iv_table["non_events"] = (
    iv_table["observations"] - iv_table["events"])

# Distribuzione relativa di default e non-default
total_events = iv_table["events"].sum()
total_non_events = iv_table["non_events"].sum()

iv_table["dist_events"] = (
    iv_table["events"] / total_events)

iv_table["dist_non_events"] = (
    iv_table["non_events"] / total_non_events)

# Weight of Evidence
iv_table["woe"] = np.log(
    iv_table["dist_non_events"] /
    iv_table["dist_events"])

# Contribution all'Information Value
iv_table["iv_component"] = (
    (iv_table["dist_non_events"] -
     iv_table["dist_events"])
    * iv_table["woe"])

# Default rate
iv_table["default_rate"] = (
    iv_table["events"] /
    iv_table["observations"])

print(iv_table)
print(f"\nInformation Value totale: "f"{iv_table['iv_component'].sum():.6f}")
# person_emp_length_missing   observations   events   non_events   dist_events   dist_non_events     woe         iv_component   default_rate
# 0                                  22070     4747        17323      0.956671          0.977375    0.021411       0.000443       0.215088
# 1                                    616      215          401      0.043329          0.022625   -0.649787       0.013454       0.349026
#
#La presenza di missingness in person_emp_length è associata a un 
#incremento significativo del default rate, dal 21,5% al 34,9%. Tuttavia, 
#la categoria missing rappresenta solo il 2,7% circa del train set e il contributo 
#complessivo della variabile alla separazione tra default e non-default rimane 
#limitato. L'Information Value manuale pari a 0,0139 è inferiore alla soglia 
#convenzionale di 0,02.
"""
person_emp_length_missing presenta un Default Rate sensibilmente più elevato
quando il dato è assente (34.90% vs 21.51%), ma il relativo Information Value
manuale è pari a circa 0.014, inferiore alla soglia di selezione di 0.02.
La variabile viene quindi esclusa dal modello finale. La decisione non implica
che la missingness sia priva di informazione, ma che il suo contributo
discriminante complessivo risulta troppo contenuto rispetto ai criteri adottati
per la scorecard.
"""

"""
RECAP FEATURE SELECTION (Optimal Binning & Information Value)
--- VARIABILI INCLUSE (7/10) ---

1. loan_percent_income
   IV = 0.947
   Forte separazione univariata del rischio. L'elevato IV e la relazione
   strutturale con loan_amnt e person_income vengono approfonditi nelle
   successive verifiche multivariate e di stabilità.

2. person_income
   IV = 0.586
   Forte separazione univariata, con Default Rate complessivamente
   decrescente all'aumentare del reddito.

3. person_home_ownership
   IV = 0.381
   Marcata separazione del rischio tra OWN, MORTGAGE e RENT/OTHER.

4. cb_person_default_on_file
   IV = 0.157
   La presenza di precedenti default è associata a un rischio osservato
   sensibilmente superiore.

5. loan_intent
   IV = 0.093
   La finalità del finanziamento contribuisce alla segmentazione del rischio.

6. loan_amnt
   IV = 0.092
   Presenta una relazione non perfettamente monotona con il rischio,
   gestita attraverso la trasformazione WoE.

7. person_emp_length
   IV = 0.056
   Capacità discriminante contenuta ma superiore alla soglia di selezione.

Nota metodologica:
loan_percent_income è strutturalmente collegata a loan_amnt e person_income.
La presenza contemporanea delle tre variabili viene quindi ulteriormente
valutata attraverso VIF sulle feature WoE e attraverso la stabilità dei
coefficienti e delle performance del modello.

--- VARIABILI ESCLUSE (3/10) ---

1. person_age
   IV = 0.012
   Esclusa: IV < 0.02.

2. cb_person_cred_hist_length
   IV = 0.005
   Esclusa: IV < 0.02.

3. person_emp_length_missing
   IV ≈ 0.014
   Esclusa: IV < 0.02. La missingness presenta una certa associazione
   con il Default Rate, ma un contributo discriminante aggregato
   insufficiente secondo il criterio di selezione adottato.
"""

# =============================================================================
# WoE TRANSFORMATION
# =============================================================================
# Dataset vuoti che conterranno le feature trasformate in WoE
X_train_woe = pd.DataFrame(index=X_train.index)
X_test_woe = pd.DataFrame(index=X_test.index)

# -----------------------------------------------------------------------------
# 1. LOAN_PERCENT_INCOME
# -----------------------------------------------------------------------------

X_train_woe["loan_percent_income"] = (
    optb_percent_income.transform(
        X_train["loan_percent_income"],
        metric="woe"))

X_test_woe["loan_percent_income"] = (
    optb_percent_income.transform(
        X_test["loan_percent_income"],
        metric="woe"))

# -----------------------------------------------------------------------------
# 2. PERSON_INCOME
# -----------------------------------------------------------------------------
X_train_woe["person_income"] = (
    optb_income.transform(
        X_train["person_income"],
        metric="woe"))

X_test_woe["person_income"] = (
    optb_income.transform(
        X_test["person_income"],
        metric="woe"))

# -----------------------------------------------------------------------------
# 3. PERSON_HOME_OWNERSHIP
# -----------------------------------------------------------------------------
X_train_woe["person_home_ownership"] = (
    optb_home.transform(
        X_train["person_home_ownership"],
        metric="woe"))


X_test_woe["person_home_ownership"] = (
    optb_home.transform(
        X_test["person_home_ownership"],
        metric="woe"))

# -----------------------------------------------------------------------------
# 4. CB_PERSON_DEFAULT_ON_FILE
# -----------------------------------------------------------------------------

X_train_woe["cb_person_default_on_file"] = (
    optb_default.transform(
        X_train["cb_person_default_on_file"],
        metric="woe"))

X_test_woe["cb_person_default_on_file"] = (
    optb_default.transform(
        X_test["cb_person_default_on_file"],
        metric="woe"))

# -----------------------------------------------------------------------------
# 5. LOAN_INTENT
# -----------------------------------------------------------------------------

X_train_woe["loan_intent"] = (
    optb_intent.transform(
        X_train["loan_intent"],
        metric="woe"))


X_test_woe["loan_intent"] = (
    optb_intent.transform(
        X_test["loan_intent"],
        metric="woe"))

# -----------------------------------------------------------------------------
# 6. LOAN_AMNT
# -----------------------------------------------------------------------------

X_train_woe["loan_amnt"] = (
    optb_loan_amnt.transform(
        X_train["loan_amnt"],
        metric="woe"))

X_test_woe["loan_amnt"] = (
    optb_loan_amnt.transform(
        X_test["loan_amnt"],
        metric="woe"))

# -----------------------------------------------------------------------------
# 7. PERSON_EMP_LENGTH
# -----------------------------------------------------------------------------

X_train_woe["person_emp_length"] = (
    optb_emp_length.transform(
        X_train["person_emp_length"],
        metric="woe"))

X_test_woe["person_emp_length"] = (
    optb_emp_length.transform(
        X_test["person_emp_length"],
        metric="woe"))

print(X_train_woe.head())
#        loan_percent_income  person_income  person_home_ownership  cb_person_default_on_file  loan_intent  loan_amnt  person_emp_length
# 27189             0.644082       1.155203               0.672921                   0.209416    -0.348296   0.063072          -0.194479
# 7695              0.145251      -0.834961              -0.507197                   0.209416     0.448826   0.481947          -0.338081
# 2580              0.644082      -0.282971              -0.507197                   0.209416     0.134099   0.007909          -0.029117
# 28610             0.644082       0.079922              -0.507197                   0.209416    -0.256623   0.193460          -0.194479
# 9742              0.644082       0.460259               0.672921                   0.209416     0.448826   0.369622          -0.029117


print("Shape X_train_woe:", X_train_woe.shape)
print("Shape X_test_woe:", X_test_woe.shape)
#Shape X_train_woe: (22686, 7)
#Shape X_test_woe: (9723, 7)

print("\nMissing values Train:")
print(X_train_woe.isnull().sum()) 
#tutti zero

print("\nMissing values Test:")
print(X_test_woe.isnull().sum()) 
#tutti zero

X_train_woe.describe().T
#                             count       mean        std        min        25%        50%        75%        max
# loan_percent_income       22686.0   0.161525   0.896496  -2.235591   0.145251   0.520623   0.644082   0.951162
# person_income             22686.0   0.142906   0.755825  -1.819531  -0.282971   0.079922   0.460259   1.155203
# person_home_ownership     22686.0   0.117163   0.648213  -0.507197  -0.507197  -0.507197   0.672921   1.213619
# cb_person_default_on_file 22686.0   0.036992   0.370321  -0.758325   0.209416   0.209416   0.209416   0.209416
# loan_intent               22686.0   0.026629   0.308007  -0.348296  -0.268502   0.134099   0.293590   0.448826
# loan_amnt                 22686.0   0.024190   0.296187  -0.680229   0.007909   0.080416   0.193460   0.481947
# person_emp_length         22686.0   0.015654   0.236302  -0.338081  -0.194479  -0.029117   0.193983   0.373581
#La dispersione dei valori WoE fornisce un'indicazione descrittiva della
#differenziazione del rischio tra i bin, ma non deve essere interpretata
#come misura diretta dell'Information Value.
#L'IV dipende infatti sia dalla distanza dei WoE sia dalla distribuzione
#relative di eventi e non-eventi nei diversi bin.

#-----------------------------------------------------------------------------
#CALCOLO DEL VIF
#-----------------------------------------------------------------------------
#| VIF    | Interpretazione                    |
#| -------| ---------------------------------- |
#| ≈ 1    | Nessuna multicollinearità          |
#| 1 – 2  | Molto bassa                        |
#| 2 – 5  | Moderata, generalmente accettabile |
#| 5 – 10 | Elevata, da approfondire           |
#| > 10   | Potenziale problema serio          |

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
# Aggiunta della costante
X_train_woe_vif = sm.add_constant(X_train_woe)

# Calcolo VIF
vif_data = pd.DataFrame({
    "feature": X_train_woe_vif.columns,
    "VIF": [
        variance_inflation_factor(
            X_train_woe_vif.values,
            i)
        for i in range(X_train_woe_vif.shape[1])]})

# Rimuoviamo la costante dalla tabella finale
vif_data = (
    vif_data
    .query("feature != 'const'")
    .sort_values("VIF", ascending=False)
    .reset_index(drop=True))

print(vif_data)
#                      feature       VIF
# 0        loan_percent_income  1.522736
# 1              person_income  1.488282
# 2                  loan_amnt  1.471180
# 3      person_home_ownership  1.100279
# 4          person_emp_length  1.084582
# 5  cb_person_default_on_file  1.008639
# 6                loan_intent  1.004030

# VIF - INTERPRETAZIONE
# Il controllo della multicollinearità viene effettuato sulle sette feature
# WoE-trasformate effettivamente utilizzate dalla regressione logistica.
# Tutti i VIF risultano inferiori a 2, con un valore massimo pari a circa
# 1.52 per loan_percent_income.
# Non emergono quindi evidenze di multicollinearità lineare rilevante nel
# design matrix utilizzato dal modello.
# Il risultato è particolarmente utile per loan_percent_income,
# person_income e loan_amnt, che presentano una relazione strutturale nei
# dati grezzi.
# La trasformazione mediante binning e WoE modifica la struttura delle
# relazioni tra le variabili originali; il VIF mostra empiricamente che,
# nella rappresentazione WoE utilizzata dalla regressione, tale relazione
# non determina livelli problematici di multicollinearità lineare.
# Il VIF valuta tuttavia esclusivamente la dipendenza lineare tra i
# predittori e non dimostra che le tre variabili contengano informazione
# completamente indipendente.
# DECISIONE:
# nessuna delle sette feature viene esclusa sulla base del VIF.

"""
tutte e tre le variabili (loan_percent_income, person_income,
loan_amnt) restano nel modello. Nessuna esclusione necessaria per
multicollinearita' - verificato empiricamente, non solo per assunzione.
"""
#-----------------------------------------------------------------------------
#IMPLEMENTAZIONE LOGIT
#------------------------------------------------------------------------------
#La regressione logistica su feature WoE rappresenta un approccio
#tradizionale e altamente interpretabile nello sviluppo delle credit scorecard.
#Alleniamo una regressione logistica sulle 7 feature WoE-trasformate.
#La regressione logistica su feature WoE rappresenta un approccio
#tradizionale e altamente interpretabile nello sviluppo delle credit scorecard.
#Con la convenzione WoE utilizzata:
#   WoE > 0 -> profilo relativamente più sicuro
#   WoE < 0 -> profilo relativamente più rischioso
#
# Poiché il target è loan_status = 1 per il default, ci aspettiamo
# coefficienti negativi: all'aumentare del WoE deve diminuire il log-odds
# di default.
 
from sklearn.linear_model import LogisticRegression

log_reg = LogisticRegression(
    penalty=None, solver="lbfgs", max_iter=1000, random_state=42)
log_reg.fit(X_train_woe, y_train)

# Tabella coefficienti integrata con Odds Ratio
coef_table = pd.DataFrame({
    "feature": X_train_woe.columns,
    "coefficient": log_reg.coef_[0],
    "odds_ratio": np.exp(log_reg.coef_[0]),
}).sort_values("coefficient", ascending=False)

print("=== COEFFICIENTI E ODDS RATIO ===")
print(coef_table.to_string(index=False))
print(f"\nIntercetta: {log_reg.intercept_[0]:.4f}")
#                      feature  coefficient  odds_ratio
#            person_emp_length    -0.173177    0.840989
#                person_income    -0.808048    0.445727
#          loan_percent_income    -0.840135    0.431652
#        person_home_ownership    -0.900741    0.406269
#                    loan_amnt    -0.916249    0.400017
#    cb_person_default_on_file    -1.156857    0.314473
#                  loan_intent    -1.300208    0.272475
#
#intercetta = -1.3112

"""
INTERPRETAZIONE DEI COEFFICIENTI LOGISTICI
Tutti i coefficienti stimati risultano negativi, in linea con la convenzione
WoE utilizzata nel progetto: valori WoE più elevati identificano profili
relativamente più favorevoli e sono quindi associati a una riduzione della
log-odds di default.

Gli Odds Ratio, ottenuti come exp(beta), risultano conseguentemente tutti
inferiori a 1. Ad esempio:

- person_income presenta un coefficiente pari a -0.808 e un Odds Ratio di
  circa 0.446;
- loan_percent_income presenta un coefficiente pari a -0.840 e un Odds Ratio
  di circa 0.432;
- cb_person_default_on_file presenta un coefficiente pari a -1.157 e un
  Odds Ratio di circa 0.314;
- loan_intent presenta il coefficiente più negativo (-1.300), corrispondente
  a un Odds Ratio di circa 0.272.

Un Odds Ratio inferiore a 1 indica che, a parità delle altre variabili,
un aumento di una unità del WoE della feature è associato a una riduzione
degli odds di default.
person_emp_length presenta invece un coefficiente sensibilmente più vicino
allo zero (-0.173) e un Odds Ratio pari a circa 0.841, suggerendo un impatto
condizionale più contenuto rispetto alle altre feature.
È tuttavia importante NON interpretare la sola magnitudine dei coefficienti
come una classifica dell'importanza delle variabili.
Nel modello WoE, l'impatto effettivo di una feature dipende infatti sia dal
coefficiente logistico sia dall'ampiezza dei valori WoE osservati nei suoi
bin. Per questo motivo l'importanza economica delle variabili verrà valutata
successivamente anche attraverso il range dei punti nella Master Scorecard.
L'intercetta del modello è pari a -1.3112 e rappresenta la log-odds di
default quando tutte le feature WoE assumono valore zero. Essa costituisce
inoltre una componente fondamentale nella successiva trasformazione del
modello logistico in Credit Score.
"""

#COEFFICIENTI
# Aggiunta della costante (intercetta) obbligatoria per statsmodels
X_train_woe_const = sm.add_constant(X_train_woe)

# Stima del modello Logit
logit_model = sm.Logit(y_train, X_train_woe_const).fit()


# SIGNIFICATIVITA' STATISTICA DEI COEFFICIENTI
coef_diagnostics = pd.DataFrame({
    "coefficient": logit_model.params,
    "std_error": logit_model.bse,
    "z_stat": logit_model.tvalues,
    "p_value": logit_model.pvalues,
    "ci_95_lower": logit_model.conf_int()[0],
    "ci_95_upper": logit_model.conf_int()[1],})

# Odds Ratio
coef_diagnostics["odds_ratio"] = np.exp(
    coef_diagnostics["coefficient"])

coef_diagnostics = coef_diagnostics.round(4)
print(coef_diagnostics)
# ==============================================================================================================
#                               coefficient  std_error   z_stat  p_value  ci_95_lower  ci_95_upper  odds_ratio
# const                            -1.3102     0.0202  -64.9385   0.0000      -1.3497      -1.2706      0.2698
# loan_percent_income              -0.8397     0.0233  -36.0048   0.0000      -0.8855      -0.7940      0.4318
# person_income                    -0.8072     0.0300  -26.9366   0.0000      -0.8659      -0.7484      0.4461
# person_home_ownership            -0.8994     0.0332  -27.0918   0.0000      -0.9645      -0.8343      0.4068
# cb_person_default_on_file        -1.1574     0.0469  -24.6812   0.0000      -1.2493      -1.0655      0.3143
# loan_intent                      -1.2964     0.0651  -19.9279   0.0000      -1.4239      -1.1689      0.2735
# loan_amnt                        -0.9147     0.0817  -11.2012   0.0000      -1.0747      -0.7546      0.4007
# person_emp_length                -0.1741     0.0865   -2.0120   0.0442      -0.3436      -0.0045      0.8402
# ==============================================================================================================

"""
SIGNIFICATIVITA' STATISTICA DEI COEFFICIENTI
La regressione Logit stimata tramite statsmodels viene utilizzata come
strumento diagnostico per valutare la significatività statistica delle
feature WoE incluse nel modello.
Tutti i coefficienti presentano segno negativo, coerentemente con la
convenzione WoE adottata, e risultano statisticamente significativi al
livello del 5%.
Per loan_percent_income, person_income, person_home_ownership,
cb_person_default_on_file, loan_intent e loan_amnt l'evidenza statistica
è particolarmente forte, con p-value inferiori a 0.001 e intervalli di
confidenza al 95% interamente negativi.

person_emp_length rappresenta invece la feature più debole del modello:
il coefficiente è pari a circa -0.174, il p-value è 0.0442 e l'intervallo
di confidenza al 95% è [-0.3436, -0.0045].
La variabile risulta quindi significativa al livello convenzionale del 5%,
ma con evidenza sensibilmente più debole rispetto alle altre feature.
Il risultato è coerente con il suo Information Value relativamente
contenuto e, come verrà mostrato successivamente nella Master Scorecard,
con un contributo limitato alla variazione complessiva del Credit Score.

DECISIONE:
person_emp_length viene mantenuta nel modello finale poiché presenta
un segnale statisticamente significativo, segno coerente con la logica
economica e contributo informativo positivo, pur rappresentando la
variabile con impatto marginale più contenuto tra quelle selezionate.
"""
#------------------------------------------------------------------------------
# Metrica                           Cosa misura                                                 Soglia orientativa
# AUC / Gini                        Potere discriminante complessivo (capacità di ordinare      AUC 0.70-0.80 accettabile, >0.80 buono.
#                                   correttamente rischiosi vs sicuri)                          Gini = 2*AUC - 1
# 
# KS Statistic (Kolmogorov-Smirnov) Massima distanza tra le distribuzioni cumulate di buoni     KS > 0.20 accettabile, > 0.40 molto buono
#                                   e cattivi — molto usata nelle scorecard bancarie
# 
# Brier Score                       Calibrazione: quanto le probabilità stimate sono vicine      Più basso = meglio
#                                   alla realtà (non solo l'ordinamento, ma il valore assoluto)


# ==============================================================================
# CONFRONTO: PRE-FITTED WoE vs FOLD-WISE WoE - IMPATTO DEL LEAKAGE RESIDUO
# ==============================================================================
# ENTRAMBE le versioni usano la stessa tecnica di validazione: Stratified
# K-Fold con 5 fold, stesso random_state=42. Gli indici di split (quali righe
# vanno in training e quali in validation, per ogni fold) sono quindi
# IDENTICI in entrambe le versioni - la stratificazione sul target e la
# suddivisione dei dati non cambiano.
#
# CIO' CHE CAMBIA: il momento in cui viene calcolato il binning WoE.
#
# VERSIONE 1 (semplificata):
#   1) Il binning WoE viene fittato UNA SOLA VOLTA, sull'INTERO train set
#      (22.686 righe), PRIMA di entrare nel ciclo di cross-validation.
#   2) Il dataset gia' trasformato (X_train_woe) viene poi diviso nei 5 fold.
#   -> Difetto: quando si valida un fold, il binning usato per costruire
#      quel dataset ha gia' "visto" (durante il proprio fit) anche le
#      osservazioni di quello stesso fold di validation. Leakage minore
#      ma concettualmente presente.
#
# VERSIONE 2 (nested, rigorosa):
#   1) Si parte dai dati GREZZI (non ancora trasformati).
#   2) Per OGNI fold, il binning WoE viene rifittato DA ZERO usando SOLO
#      i dati di training di quel fold specifico (4 fold su 5).
#   3) Il fold di validation viene trasformato in WoE usando quel binning
#      "pulito", che non lo ha mai visto durante il proprio fit.
#   -> Nessuna forma di leakage tra training e validation all'interno
#      della cross-validation.
# 
# ==============================================================================
# 1. SETUP E FUNZIONI 
# ==============================================================================
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve

# Definizione tipo di ciascuna variabile (necessario per OptimalBinning)
NUMERIC_FEATURES = [
    "loan_percent_income",
    "person_income",
    "loan_amnt",
    "person_emp_length",]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "cb_person_default_on_file",
    "loan_intent",]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def calcola_ks(y_true, y_pred_proba):
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    return np.max(tpr - fpr)


def fit_binning_su_fold(X_fold_train_raw, y_fold_train):
    """
    Rifitta il binning WoE per tutte le feature, usando SOLO i dati
    grezzi del training di questo specifico fold.
    Restituisce un dizionario {nome_feature: oggetto_binning_fittato}.
    """
    binning_objects = {}

    for feat in NUMERIC_FEATURES:
        optb = OptimalBinning(name=feat, dtype="numerical", solver="cp")
        optb.fit(X_fold_train_raw[feat], y_fold_train)
        binning_objects[feat] = optb

    for feat in CATEGORICAL_FEATURES:
        optb = OptimalBinning(name=feat, dtype="categorical", solver="mip")
        optb.fit(X_fold_train_raw[feat], y_fold_train)
        binning_objects[feat] = optb

    return binning_objects


def trasforma_con_binning(X_raw, binning_objects):
    """
    Applica (solo transform, mai fit) i binning già fittati a un dataset.
    """
    X_woe = pd.DataFrame(index=X_raw.index)
    for feat, optb in binning_objects.items():
        X_woe[feat] = optb.transform(X_raw[feat], metric="woe")
    return X_woe


# ==============================================================================
# VERSIONE 1 - STATIFIED K-FOLD SEMPLIFICATA (binning fittato una volta sul train intero,
# poi K-Fold applicata sopra X_train_woe già trasformato)
# ==============================================================================

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results_v1 = []

for fold_n, (train_idx, val_idx) in enumerate(skf.split(X_train_woe, y_train), start=1):
    
    X_fold_train, X_fold_val = X_train_woe.iloc[train_idx], X_train_woe.iloc[val_idx]
    y_fold_train, y_fold_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
    
    model_fold = LogisticRegression(
        penalty=None, solver="lbfgs", max_iter=1000, random_state=42
    )
    model_fold.fit(X_fold_train, y_fold_train)
    
    y_pred_proba = model_fold.predict_proba(X_fold_val)[:, 1]
    
    auc = roc_auc_score(y_fold_val, y_pred_proba)
    gini = 2 * auc - 1
    ks = calcola_ks(y_fold_val, y_pred_proba)
    
    results_v1.append({"fold": fold_n, "AUC": auc, "Gini": gini, "KS": ks})
    print(f"Fold {fold_n}: AUC = {auc:.4f} | Gini = {gini:.4f} | KS = {ks:.4f}")

results_df_v1 = pd.DataFrame(results_v1)
print("\n--- Riepilogo (K-Fold semplificata) ---")
print(f"AUC  media: {results_df_v1['AUC'].mean():.4f}  (std: {results_df_v1['AUC'].std():.4f})")
print(f"Gini media: {results_df_v1['Gini'].mean():.4f}  (std: {results_df_v1['Gini'].std():.4f})")
print(f"KS   media: {results_df_v1['KS'].mean():.4f}  (std: {results_df_v1['KS'].std():.4f})")
# Fold 1: AUC = 0.8302 | Gini = 0.6603 | KS = 0.5062
# Fold 2: AUC = 0.8356 | Gini = 0.6712 | KS = 0.5110
# Fold 3: AUC = 0.8211 | Gini = 0.6421 | KS = 0.4837
# Fold 4: AUC = 0.8348 | Gini = 0.6695 | KS = 0.5166
# Fold 5: AUC = 0.8260 | Gini = 0.6519 | KS = 0.4923

# --- Riepilogo (K-Fold semplificata) ---
# AUC  media: 0.8295  (std: 0.0061)
# Gini media: 0.6590  (std: 0.0122)
# KS   media: 0.5020  (std: 0.0136)

# ==============================================================================
#VERSIONE 2  STRATIFIED K-FOLD CROSS VALIDATION - FOLD-WISE WoE
# ==============================================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

for fold_n, (train_idx, val_idx) in enumerate(skf.split(X_train[ALL_FEATURES], y_train), start=1):

    # Dati GREZZI (non ancora WoE) del fold corrente
    X_fold_train_raw = X_train[ALL_FEATURES].iloc[train_idx]
    X_fold_val_raw = X_train[ALL_FEATURES].iloc[val_idx]
    y_fold_train = y_train.iloc[train_idx]
    y_fold_val = y_train.iloc[val_idx]

    # STEP 1: fit del binning SOLO sul training di questo fold
    binning_objects = fit_binning_su_fold(X_fold_train_raw, y_fold_train)

    # STEP 2: trasformazione WoE di train e validation con quel binning
    X_fold_train_woe = trasforma_con_binning(X_fold_train_raw, binning_objects)
    X_fold_val_woe = trasforma_con_binning(X_fold_val_raw, binning_objects)

    # STEP 3: training del modello
    model_fold = LogisticRegression(
        penalty=None, solver="lbfgs", max_iter=1000, random_state=42
    )
    model_fold.fit(X_fold_train_woe, y_fold_train)

    # STEP 4: valutazione sul validation fold
    y_pred_proba = model_fold.predict_proba(X_fold_val_woe)[:, 1]

    auc = roc_auc_score(y_fold_val, y_pred_proba)
    gini = 2 * auc - 1
    ks = calcola_ks(y_fold_val, y_pred_proba)

    results.append({"fold": fold_n, "AUC": auc, "Gini": gini, "KS": ks})
    print(f"Fold {fold_n}: AUC = {auc:.4f} | Gini = {gini:.4f} | KS = {ks:.4f}")

results_df = pd.DataFrame(results)
print("\n--- Riepilogo (Stratified CV) ---")
print(f"AUC  media: {results_df['AUC'].mean():.4f}  (std: {results_df['AUC'].std():.4f})")
print(f"Gini media: {results_df['Gini'].mean():.4f}  (std: {results_df['Gini'].std():.4f})")
print(f"KS   media: {results_df['KS'].mean():.4f}  (std: {results_df['KS'].std():.4f})")

# Fold 1: AUC = 0.8286 | Gini = 0.6572 | KS = 0.5016
# Fold 2: AUC = 0.8334 | Gini = 0.6667 | KS = 0.5090
# Fold 3: AUC = 0.8196 | Gini = 0.6392 | KS = 0.4832
# Fold 4: AUC = 0.8337 | Gini = 0.6674 | KS = 0.5154
# Fold 5: AUC = 0.8244 | Gini = 0.6488 | KS = 0.4908

# --- Riepilogo (Stratified CV) ---
# AUC  media: 0.8279  (std: 0.0060)
# Gini media: 0.6559  (std: 0.0121)
# KS   media: 0.5000  (std: 0.0131)

"""
==============================================================================
CONFRONTO PRE-FITTED WoE vs FOLD-WISE WoE
==============================================================================
Entrambe le procedure utilizzano la stessa Stratified 5-Fold
Cross-Validation. La differenza riguarda esclusivamente il momento in cui
vengono stimati binning e Weight of Evidence.

VERSIONE 1 - PRE-FITTED WoE
Il binning viene stimato una sola volta sull'intero Training Set e la
Cross-Validation viene successivamente applicata ai dati già trasformati
in WoE.
Questa procedura introduce un potenziale leakage all'interno della
Cross-Validation, perché le osservazioni appartenenti al validation fold
hanno contribuito indirettamente alla determinazione dei bin e dei WoE.

VERSIONE 2 - FOLD-WISE WoE
Per ogni fold, binning e WoE vengono stimati esclusivamente sulle
osservazioni appartenenti al relativo training fold. Il validation fold
viene successivamente trasformato utilizzando esclusivamente i parametri
appresi sul training fold.
La procedura fold-wise elimina il principale rischio di leakage associato
alla trasformazione WoE: per ciascun fold, Optimal Binning e relativi WoE
vengono infatti stimati esclusivamente sul training fold e successivamente
applicati al validation fold.
La procedura rappresenta quindi una validazione più rigorosa rispetto
all'utilizzo di WoE pre-fittati sull'intero Development Sample.
Non costituisce tuttavia una nested Cross-Validation completa dell'intera
pipeline. La mediana utilizzata per l'imputazione di person_emp_length e
la selezione delle feature tramite Information Value sono state definite
precedentemente sull'intero Development Sample.
Di conseguenza, la validazione può essere considerata leakage-free rispetto
alla stima di Binning/WoE e della regressione logistica all'interno dei fold,
ma non rispetto a tutte le decisioni preliminari di preprocessing e feature
selection.
Una validazione completamente nested richiederebbe di ripetere anche
imputazione e feature selection all'interno di ciascun training fold.
Nel presente progetto tale implementazione non viene introdotta, poiché
l'obiettivo della Cross-Validation è principalmente verificare la stabilità
del modello e ridurre il leakage derivante dalla stima dei WoE, mentre la
valutazione finale out-of-sample rimane affidata al Test Set separato.

RISULTATI MEDI SUI 5 FOLD

                         Pre-fitted WoE    Fold-wise WoE    Differenza
AUC                          0.8295           0.8279          -0.0016
Gini                         0.6590           0.6559          -0.0031
KS                           0.5020           0.5000          -0.0020
AUC std                      0.0061           0.0060          ~0.0000

La procedura leakage-free produce metriche leggermente inferiori, nella
direzione attesa qualora la trasformazione pre-fitted introduca un lieve
ottimismo nella validazione.
L'impatto osservato è tuttavia molto contenuto: l'AUC diminuisce di circa
0.0016 e la dispersione tra i fold rimane praticamente invariata.
La ridotta deviazione standard dell'AUC (circa 0.006) indica inoltre che
la capacità discriminante risulta consistente tra le diverse partizioni
del Development Sample.

DECISIONE METODOLOGICA
La versione fold-wise viene adottata come procedura definitiva per tutte
le successive analisi Out-of-Fold.
Le probabilità OOF utilizzate per Threshold Analysis, segmentazione del
rischio e altre verifiche sul Development Sample saranno quindi generate
senza utilizzare informazioni provenienti dal validation fold durante
la stima del binning e dei WoE.
"""
#-----------------------------------------------------------------------------
#VALUTAZIONE TEST SET
#-----------------------------------------------------------------------------
# Predizione delle probabilità di default sul test set (mai visto finora)
y_test_pred_proba = log_reg.predict_proba(X_test_woe)[:, 1]

# Metriche di valutazione finale
auc_test = roc_auc_score(y_test, y_test_pred_proba)
gini_test = 2 * auc_test - 1
ks_test = calcola_ks(y_test, y_test_pred_proba)

print("=== VALUTAZIONE FINALE SU TEST SET ===")
print(f"AUC:  {auc_test:.4f}")
print(f"Gini: {gini_test:.4f}")
print(f"KS:   {ks_test:.4f}")
# === VALUTAZIONE FINALE SU TEST SET ===
# AUC:  0.8257
# Gini: 0.6513
# KS:   0.4894

"""
VALUTAZIONE FINALE OUT-OF-SAMPLE SU TEST SET
Il Test Set non viene utilizzato per la stima dei parametri del modello
né per le principali decisioni di sviluppo successive allo split.
In particolare, le osservazioni del Test Set non contribuiscono alla stima
della mediana utilizzata per l'imputazione, all'Optimal Binning, alla
trasformazione WoE, alla selezione delle feature tramite Information Value,
alla stima della regressione logistica o alla costruzione delle predizioni
Out-of-Fold.
Le analisi esplorative iniziali sono state effettuate sull'intero dataset
con finalità descrittive; a partire dallo split Train/Test, tutte le
operazioni che apprendono parametri dai dati vengono invece effettuate
sul Development Sample.
Il Test Set viene quindi utilizzato come hold-out out-of-sample per la
valutazione finale della capacità di generalizzazione del modello.

Modello valutato:
regressione logistica definitiva allenata sull'intero Development Sample,
utilizzando il binning e la trasformazione WoE stimati esclusivamente sul
Development Sample.
I modelli stimati nei singoli fold della Cross-Validation non rappresentano
il modello finale: vengono utilizzati per ottenere predizioni Out-of-Fold
e una stima più robusta della performance durante lo sviluppo.
RISULTATI

                    Fold-wise OOF          Test Set          Differenza
   AUC                  0.8279               0.8257            -0.0022
   Gini                 0.6559               0.6513            -0.0046
   KS                   0.5000               0.4894            -0.0106

INTERPRETAZIONE
Le metriche ottenute sul Test Set risultano molto vicine a quelle osservate
attraverso la validazione Out-of-Fold sul Development Sample.
L'AUC diminuisce da 0.8279 a 0.8257, il Gini da 0.6559 a 0.6513 e il KS
da 0.5000 a 0.4894.
Le differenze sono contenute e non evidenziano, nel campione disponibile,
un deterioramento rilevante della capacità discriminante out-of-sample.
Il risultato supporta quindi una buona capacità di generalizzazione del
modello sul hold-out disponibile.
Non è tuttavia opportuno interpretare questa evidenza come prova definitiva
di assenza di overfitting o di stabilità futura del modello: Train e Test
provengono dallo stesso dataset originario e non rappresentano differenti
periodi temporali o condizioni del ciclo economico.

Il risultato finale sul Test Set:

    AUC  = 0.8257
    Gini = 0.6513
    KS   = 0.4894
conferma una buona capacità del modello di ordinare i clienti in funzione
del rischio di default nel campione out-of-sample disponibile.
"""

# =============================================================================
# CALIBRAZIONE
# =============================================================================
# La discriminazione misura la capacità del modello di ordinare i clienti
# per rischio. La calibrazione valuta invece se i livelli di PD stimati
# corrispondono ai Default Rate effettivamente osservati.
# Ad esempio, per clienti ai quali il modello assegna una PD del 10%,
# ci aspettiamo idealmente un Default Rate osservato prossimo al 10%.

#BRIER SCORE 
from sklearn.metrics import brier_score_loss

brier_test = brier_score_loss(
    y_test,
    y_test_pred_proba)

print("=== BRIER SCORE ===")
print(f"Brier Score Test: {brier_test:.4f}")
#Brier Score Test: 0.1158

default_rate_train = y_train.mean()

y_pred_baseline = np.full(
    shape=len(y_test),
    fill_value=default_rate_train)

brier_baseline = brier_score_loss(
    y_test,
    y_pred_baseline)

print("=== CONFRONTO BRIER SCORE ===")
print(f"Brier Score Modello:  {brier_test:.4f}")
print(f"Brier Score Baseline: {brier_baseline:.4f}")
# === CONFRONTO BRIER SCORE ===
# Brier Score Modello:  0.1158
# Brier Score Baseline: 0.1708
# Il Brier Score misura la qualità complessiva delle probabilità di default
# stimate dal modello. A differenza dell'AUC e del KS, che valutano
# principalmente la capacità discriminante del modello, il Brier Score valuta
# quanto le probabilità previste siano vicine agli esiti effettivamente osservati.
#
# Per valutare correttamente questo risultato, il modello viene confrontato con
# una baseline naive che assegna a tutti i clienti la stessa probabilità di
# default, pari al default rate medio osservato nel Training Set.
#
# La riduzione relativa del Brier Score è pari a circa il 32%:
#     (0.1708 - 0.1158) / 0.1708 ≈ 32%
#
# Questo risultato conferma che il modello non si limita a discriminare
# correttamente tra clienti più o meno rischiosi, come già evidenziato da
# AUC e KS, ma produce probabilità di default complessivamente più vicine
# agli esiti effettivamente osservati rispetto a una previsione costante.
# Tuttavia, il Brier Score rappresenta una misura aggregata dell'errore.
# Un buon valore complessivo non garantisce necessariamente che il modello
# sia calibrato correttamente in tutte le fasce di rischio.
# Per questo motivo, il passo successivo consiste nell'analizzare la
# Calibration Curve e confrontare, lungo diversi livelli di PD prevista,
# la probabilità media stimata dal modello con il tasso di default
# effettivamente osservato.


#CALIBRATION CURVE
#se il modello sta sopra alla diagonale (Previsto < Osservato) --> 
#il modello sta sottostimando il rischio. 
#(ad esempio P(D))=20% ma nella realtà il 30% va in default.

#Se il modello sotto alla diagonale (Previsto > Osservato) -->
#il modello sta sovrastimando il rischio.
#P(D)=30% ma ma nella realtà il 20% va in default.
#Questo potrebbe portare a: rifiutare clienti buoni;
#applicare pricing troppo elevato; ridurre inutilmente il volume di credito.

from sklearn.calibration import calibration_curve

prob_true, prob_pred = calibration_curve(
    y_test,
    y_test_pred_proba,
    n_bins=10,
    strategy="quantile") #dividere il test set in gruppi con un numero 
                         #di osservazioni più equilibrato.

plt.figure(figsize=(8, 6))
plt.plot(
    prob_pred,
    prob_true,
    marker="o",
    label="Logistic Regression")
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Observed Default Rate")
plt.title("Calibration Curve - Test Set")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("figures/calibration_curve.png", dpi=300, bbox_inches="tight")
plt.show()
#Per le fasce di rischio basso (PD <15%), il modello sottostimando leggeremente 
#il rischio
# === CALIBRATION PROFILE: INTERPRETAZIONE DELLA CALIBRATION CURVE ===
# La Calibration Curve confronta, per gruppi di clienti caratterizzati da
# livelli simili di PD stimata, la probabilità media prevista dal modello
# con il Default Rate effettivamente osservato.
#
# La diagonale rappresenta la calibrazione ideale:
#
#     PD prevista = Default Rate osservato
#
# L'analisi evidenzia una miscalibration locale non lineare.
#
# Nelle fasce di rischio basse il modello tende prevalentemente a
# sottostimare il rischio osservato. Nelle fasce intermedie e medio-alte
# emerge invece una tendenza alla sovrastima, mentre nella fascia di rischio
# più estrema il Default Rate osservato torna a superare la PD prevista.
#
# Il risultato deve essere distinto dalla capacità discriminante:
# il modello può mantenere un buon ordinamento dei clienti per rischio
# pur presentando differenze locali nel livello assoluto delle PD.
#
# La calibrazione viene quindi approfondita attraverso l'analisi per decili
# e mediante Calibration Intercept e Calibration Slope.


#Tabella di calibrazione per decili
calibration_df = pd.DataFrame({
    "actual_default": y_test,
    "predicted_pd": y_test_pred_proba})

calibration_df["pd_decile"] = pd.qcut(
    calibration_df["predicted_pd"],
    q=10,
    duplicates="drop")

calibration_table = (
    calibration_df
    .groupby("pd_decile", observed=True)
    .agg(
        observations=("actual_default", "count"),
        predicted_pd=("predicted_pd", "mean"),
        observed_default_rate=("actual_default", "mean"),
        defaults=("actual_default", "sum")))

calibration_table["calibration_gap"] = (
    calibration_table["observed_default_rate"]
    - calibration_table["predicted_pd"])

print(calibration_table)
#Calibration Gap=Observed Default Rate−Predicted PD
#Gap positivo → il modello sottostima il rischio;
#Gap negativo → il modello sovrastima il rischio.

#                                       observations predicted_pd  observed_default_rate  defaults  calibration_gap
# pd_decile                                                                                                    
# (0.0033299999999999996, 0.0266]           973      0.018155               0.024666        24         0.006511
# (0.0266, 0.0424]                          972      0.033993               0.056584        55         0.022591
# (0.0424, 0.0618]                          972      0.051604               0.073045        71         0.021441
# (0.0618, 0.087]                           972      0.073859               0.091564        89         0.017705
# (0.087, 0.122]                            973      0.103736               0.112025       109         0.008289
# (0.122, 0.175]                            973      0.147410               0.167523       163         0.020113
# (0.175, 0.251]                            971      0.208809               0.177137       172        -0.031672
# (0.251, 0.38]                             972      0.308943               0.236626       230        -0.072318
# (0.38, 0.629]                             972      0.488053               0.388889       378        -0.099164
# (0.629, 0.978]                            973      0.783138               0.858171       835         0.075032

"""
CONCLUSIONE SULLA DISCRIMINAZIONE E CALIBRAZIONE

Il modello presenta una buona capacità discriminante e risulta 
complessivamente ragionevolmente calibrato. Tuttavia, l'analisi della 
calibration curve e dei decili evidenzia una miscalibration non lineare 
lungo la distribuzione delle Probability of Default.

Le deviazioni tra PD prevista e tasso di default osservato non seguono infatti
un andamento uniforme: il modello tende a sottostimare il rischio nelle fasce
più basse, a sovrastimarlo nelle fasce di rischio intermedio e a sottostimarlo
nuovamente nella fascia di rischio più elevata.

Il modello risulta quindi efficace nell'ordinare i soggetti in funzione del
rischio di default, mentre la stima del livello assoluto di PD presenta ancora
alcuni margini di miglioramento. Un'eventuale fase di ricalibrazione potrà
essere valutata successivamente, senza compromettere la capacità discriminante
del modello.
"""

# ==============================================================================
# CALIBRATION INTERCEPT E CALIBRATION SLOPE
# ==============================================================================
#
#Calibration Intercept e Calibration Slope permettono di valutare
#quantitativamente la calibrazione globale del modello.
#
#Calibration Intercept ci dice se, mediamente, il modello:
#sottostima sistematicamente le PD;
#sovrastima sistematicamente le PD.
#Il valore ideale è Calibration Intercept=0

#Calibration Slope ci dice se le probabilità previste sono troppo o troppo 
#poco estreme. Il valore ideale = 1. 
#Valori < 1 PD troppo estreme → possibile overfitting
#Valori > 1 PD troppo concentrate verso la media → possibile underfitting

# Modello di calibrazione:
#
# logit(P(Y=1)) = alpha + beta * logit(PD_predetta)
#
# Valori ideali:
#   alpha = 0  -> assenza di sovra/sottostima sistematica del rischio
#   beta  = 1  -> corretta dispersione delle probabilità
#
# ==============================================================================

from scipy.special import logit
import statsmodels.api as sm

# Evitiamo eventuali probabilità esattamente pari a 0 o 1,
# per le quali il logit sarebbe infinito.
eps = 1e-6

y_test_pred_clipped = np.clip(
    y_test_pred_proba,
    eps,
    1 - eps)

# Trasformazione delle PD previste nella scala log-odds
logit_pred = logit(y_test_pred_clipped)

# Aggiungiamo la costante per stimare il Calibration Intercept
X_calibration = sm.add_constant(logit_pred)

# Regressione logistica:
# target reale ~ logit delle probabilità previste
calibration_model = sm.Logit(
    y_test,
    X_calibration
).fit(disp=False)

# Estrazione dei parametri
calibration_intercept = calibration_model.params[0]
calibration_slope = calibration_model.params[1]

print("=== CALIBRATION DIAGNOSTICS ===")
print(f"Calibration Intercept: {calibration_intercept:.4f}")
print(f"Calibration Slope:     {calibration_slope:.4f}")
# === CALIBRATION DIAGNOSTICS ===
# Calibration Intercept: -0.0628
# Calibration Slope:     0.9624
"""
Il Calibration Intercept è pari a -0.0628, valore molto vicino al
riferimento ideale di 0. Il modello non presenta quindi una rilevante
distorsione sistematica nel livello complessivo delle probabilità di
default, pur mostrando una lieve tendenza globale alla sovrastima del
rischio.

Il Calibration Slope è pari a 0.9624, anch'esso molto vicino al valore
ideale di 1. Il valore leggermente inferiore all'unità suggerisce che le
probabilità prodotte dal modello siano lievemente troppo estreme, ma
l'entità dello scostamento risulta contenuta.

Nel complesso, Calibration Intercept e Calibration Slope indicano quindi
una buona calibrazione globale del modello.

Questo risultato non contraddice le deviazioni precedentemente osservate
nella calibration curve e nell'analisi per decili. Intercept e slope
forniscono infatti una sintesi globale e lineare sulla scala logit, mentre
l'analisi per fasce di rischio ha evidenziato una miscalibration locale
non lineare: lieve sottostima nelle fasce a basso rischio, sovrastima
nelle fasce medio-alte e nuova sottostima nel segmento a rischio estremo.

Il modello può pertanto essere considerato complessivamente ben calibrato
a livello globale, pur presentando margini di miglioramento nella
calibrazione locale delle PD.
"""
# ==============================================================================
# CONFIDENCE INTERVAL - CALIBRATION INTERCEPT E CALIBRATION SLOPE
# ==============================================================================

# Estrazione dei coefficienti
params = calibration_model.params

# Standard Error
std_errors = calibration_model.bse

# Intervalli di confidenza al 95%
conf_int = calibration_model.conf_int(alpha=0.05)

# P-value standard di statsmodels
p_values = calibration_model.pvalues

calibration_diagnostics = pd.DataFrame({
    "Estimate": params,
    "Std_Error": std_errors,
    "CI_95_Lower": conf_int[0],
    "CI_95_Upper": conf_int[1],
    "P_value_vs_0": p_values
})

# Rinominiamo le righe per leggibilità
calibration_diagnostics.index = [
    "Calibration Intercept",
    "Calibration Slope"
]

print("=== CALIBRATION DIAGNOSTICS WITH 95% CI ===")
print(calibration_diagnostics.round(4))
# === CALIBRATION DIAGNOSTICS WITH 95% CI ===
#                        Estimate  Std_Error  CI_95_Lower  CI_95_Upper  P_value_vs_0
# Calibration Intercept   -0.0628     0.0364      -0.1342       0.0086         0.085
# Calibration Slope        0.9624     0.0223       0.9186       1.0061         0.000

from scipy.stats import norm

# ==============================================================================
# TEST RISPETTO AI VALORI IDEALI DI CALIBRAZIONE
# ==============================================================================
#Per un modello perfettamente calibrato vogliamo che H0​:β=1 quindi vogliamo
#fare un test specifico rispetto a 1. Invece, per l'intercept invece il test 
#standard è già quello corretto:H0​:α=0

# --- INTERCEPT ---
# H0: Calibration Intercept = 0

z_intercept = (
    calibration_intercept / calibration_model.bse.iloc[0])

p_intercept = 2 * (
    1 - norm.cdf(abs(z_intercept)))


# --- SLOPE ---
# H0: Calibration Slope = 1

z_slope = (
    (calibration_slope - 1) /
    calibration_model.bse.iloc[1])

p_slope = 2 * (
    1 - norm.cdf(abs(z_slope)))


print("\n=== TEST VS CALIBRAZIONE IDEALE ===")

print(
    f"Intercept: z = {z_intercept:.4f} | "
    f"p-value (H0: intercept = 0) = {p_intercept:.4f}")

print(
    f"Slope:     z = {z_slope:.4f} | "
    f"p-value (H0: slope = 1) = {p_slope:.4f}")
# === TEST VS CALIBRAZIONE IDEALE ===
# Intercept: z = -1.7226 | p-value (H0: intercept = 0) = 0.0850
# Slope:     z = -1.6851 | p-value (H0: slope = 1) = 0.0920
# Per l'intercetta il p-value (0.085) è superiore a 0.05:
# non rifiutiamo H0: alpha = 0.
#
# Per la slope il p-value (0.092) è superiore a 0.05:
# non rifiutiamo H0: beta = 1.
#
# Questo non dimostra che i parametri siano esattamente uguali ai valori ideali,
# ma indica che, al livello di significatività del 5%, non emerge evidenza
# statistica sufficiente per concludere che siano differenti.
"""
La calibrazione globale del modello è stata ulteriormente valutata attraverso
Calibration Intercept e Calibration Slope.

I valori ideali per un modello perfettamente calibrato sono:

    Calibration Intercept = 0
    Calibration Slope     = 1

RISULTATI:

    Calibration Intercept = -0.0628
    95% CI                = [-0.1342, 0.0086]
    p-value H0: alpha = 0 = 0.0850

    Calibration Slope     = 0.9624
    95% CI                = [0.9186, 1.0061]
    p-value H0: beta = 1  = 0.0920


CALIBRATION INTERCEPT

L'intercept stimato (-0.0628) è molto vicino al valore ideale di zero e
suggerisce, a livello puntuale, una lieve tendenza complessiva del modello
alla sovrastima del rischio. Tuttavia, l'intervallo di confidenza al 95% contiene 
lo zero e il test dell'ipotesi H0: alpha = 0 restituisce un p-value pari a 0.085.
Al livello di significatività del 5% non emerge quindi evidenza statistica
sufficiente per concludere che il Calibration Intercept sia diverso dal
valore ideale.

CALIBRATION SLOPE
La slope stimata è pari a 0.9624, molto vicina al valore ideale di 1.
Il valore leggermente inferiore all'unità suggerisce, a livello puntuale,
che le probabilità prodotte dal modello possano essere lievemente troppo
estreme. Tuttavia, l'intervallo di confidenza al 95% [0.9186, 1.0061] contiene il
valore ideale di 1 e il test specifico H0: beta = 1 restituisce un p-value
pari a 0.092. Anche in questo caso, al livello di significatività del 5% 
non emerge evidenza sufficiente per concludere che la Calibration Slope 
sia diversa dal valore ideale.

CONCLUSIONE
Calibration Intercept e Calibration Slope non mostrano evidenza statistica,
al livello del 5%, di una deviazione dalla calibrazione globale ideale.
Questo risultato è coerente con una calibrazione globale complessivamente
ragionevole e con il buon Brier Score osservato.
Tale conclusione non esclude tuttavia la presenza di errori locali di
calibrazione. La Calibration Curve e l'analisi per decili hanno infatti
evidenziato un pattern non lineare, con sottostima nelle fasce a basso
rischio, sovrastima nelle fasce medio-alte e nuova sottostima nella fascia
di rischio estremo.
Tali deviazioni locali non si traducono tuttavia in una miscalibration
globale sufficientemente forte da giustificare, allo stato attuale,
l'introduzione di una procedura di recalibration post-hoc. Inoltre, calibrare 
direttamente sul test set comprometterebbe il suo ruolo di hold-out indipendente. 
Una eventuale recalibration richiederebbe quindi
un calibration set separato o una procedura cross-fitted dedicata.

DECISIONE:
Le probabilita' prodotte direttamente dalla Logistic Regression vengono
mantenute come stime finali del modello, senza applicare Platt Scaling
o Isotonic Regression.
La miscalibration locale osservata viene documentata come limite del
modello e potra' essere oggetto di monitoraggio e futura recalibration
in presenza di un campione temporale indipendente.
"""
#-----------------------------------------------------------------------------
#THRESHOLD ANALYSIS
#-----------------------------------------------------------------------------
#Non usiamo il valore del 50% (scikit-learn applica implicitamente quel valore)
#perché non c'è alcuna ragione bancaria per cui un cliente debba essere 
#considerato rischioso solo quando la P(D) > 50%. Anzi, per un portafoglio 
#creditizio una PD del 20% potrebbe già rappresentare un rischio molto elevato.
#abbassando la threshold intercettiamo più default ma rischiamo di classificare 
#come rischiosi anche più clienti che in realtà sarebbero buoni.
#Per scegliere la threshold utilizziamo quindi le predizioni out-of-fold del 
#training set, generate dalla Stratified K-Fold leakage-free già costruito.

# OUT-OF-FOLD PREDICTIONS PER THRESHOLD ANALYSIS
oof_pred_proba = pd.Series(
    index=X_train.index,
    dtype=float)

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42)

for fold_n, (train_idx, val_idx) in enumerate(
    skf.split(X_train[ALL_FEATURES], y_train),
    start=1):

    # Raw data del fold
    X_fold_train_raw = (
        X_train[ALL_FEATURES]
        .iloc[train_idx])

    X_fold_val_raw = (
        X_train[ALL_FEATURES]
        .iloc[val_idx])

    y_fold_train = y_train.iloc[train_idx]

    # Fit binning esclusivamente sul training fold
    binning_objects = fit_binning_su_fold(
        X_fold_train_raw,
        y_fold_train)

    # WoE transformation
    X_fold_train_woe = trasforma_con_binning(
        X_fold_train_raw,
        binning_objects)

    X_fold_val_woe = trasforma_con_binning(
        X_fold_val_raw,
        binning_objects)

    # Logistic Regression
    model_fold = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=1000,
        random_state=42)

    model_fold.fit(
        X_fold_train_woe,
        y_fold_train)

    # OOF probabilities
    oof_pred_proba.iloc[val_idx] = (
        model_fold.predict_proba(
            X_fold_val_woe
        )[:, 1])

print(
    f"OOF missing probabilities: "
    f"{oof_pred_proba.isna().sum()}")

print(
    f"Mean OOF PD: "
    f"{oof_pred_proba.mean():.2%}")

print(
    f"Observed Default Rate Train: "
    f"{y_train.mean():.2%}")
# === OOF ALIGNMENT METRICS ===
# OOF missing probabilities: 0
# Mean OOF PD: 21.87%
# Observed Default Rate Train: 21.87%

#La PD media OOF coincide con il Default Rate osservato nel Development
#Sample (21.87%), indicando un buon allineamento medio tra probabilità
# prevista e frequenza osservata.
#Questo controllo riguarda tuttavia soltanto la calibrazione-in-the-large:
#non garantisce che le PD siano correttamente calibrate nelle diverse
#fasce di rischio, aspetto verificato successivamente mediante Brier Score,
#Calibration Intercept/Slope e Calibration Curve.

"""
==============================================================================
OOF PREDICTIONS - ALIGNMENT CHECK
Le probabilità Out-of-Fold sono disponibili per tutte le osservazioni del
Training Set, senza valori mancanti.

La PD media OOF è pari al 21.87%, coincidente con il Default Rate osservato
nel Development Sample.
Questa uguaglianza è coerente con la struttura della regressione logistica
con intercetta e con la costruzione delle predizioni OOF sui diversi fold.
È importante sottolineare che questo controllo riguarda l'allineamento medio
delle probabilità e non dimostra, da solo, una perfetta calibrazione del
modello lungo l'intera distribuzione del rischio.

Le predizioni OOF rappresentano la base appropriata per le successive
analisi di threshold e segmentazione del rischio sul Development Sample,
poiché ogni osservazione viene valutata da un modello che non l'ha utilizzata
nella propria fase di training.
"""

#costruzione matrice di confusione
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score)

thresholds = np.arange(
    0.05,
    0.51,
    0.025)

threshold_results = []

for threshold in thresholds:

    y_pred = (
        oof_pred_proba >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_train,
        y_pred
    ).ravel()

    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)

    precision = precision_score(
        y_train,
        y_pred,
        zero_division=0)

    f1 = f1_score(
        y_train,
        y_pred,
        zero_division=0)

    false_negative_rate = fn / (fn + tp)
    false_positive_rate = fp / (fp + tn)

    predicted_high_risk_rate = y_pred.mean()

    threshold_results.append({
        "threshold": threshold,
        "recall_default": recall,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1,
        "false_negative_rate": false_negative_rate,
        "false_positive_rate": false_positive_rate,
        "predicted_high_risk_rate": predicted_high_risk_rate,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn
    })

threshold_table = pd.DataFrame(
    threshold_results)

print(threshold_table.round(4))
#recall_default: Tra tutti quelli che realmente vanno in default:quanti ne intercettiamo?

#false_negative_rate: Tra tutti i default:quanti clienti rischiosi lasciamo 
#erroneamente passare come non-default?

#specificity: Tra i clienti realmente buoni: quanti riconosciamo correttamente 
#come non-default?

#false_positive_rate: Quanti clienti buoni classifichiamo erroneamente come rischiosi.

#predicted_high_risk_rate: Quanta parte del portafoglio sarebbe classificata come 
#rischiosa utilizzando questa threshold?

# === THRESHOLD ANALYSIS AND CONFUSION MATRIX ===
#     threshold  recall_default  specificity  precision  f1_score  false_negative_rate  false_positive_rate  predicted_high_risk_rate    TP     FP     TN    FN
# 0       0.050          0.9565       0.2942     0.2750    0.4272               0.0435               0.7058                    0.7606  4746  12510   5214   216
# 1       0.075          0.9121       0.4224     0.3066    0.4589               0.0879               0.5776                    0.6508  4526  10237   7487   436
# 2       0.100          0.8688       0.5217     0.3371    0.4857               0.1312               0.4783                    0.5637  4311   8477   9247   651
# 3       0.125          0.8287       0.5999     0.3670    0.5087               0.1713               0.4001                    0.4939  4112   7092  10632   850
# 4       0.150          0.7948       0.6568     0.3933    0.5263               0.2052               0.3432                    0.4420  3944   6083  11641  1018
# 5       0.175          0.7600       0.7086     0.4220    0.5427               0.2400               0.2914                    0.3939  3771   5164  12560  1191
# 6       0.200          0.7279       0.7556     0.4547    0.5597               0.2721               0.2444                    0.3502  3612   4332  13392  1350
# 7       0.225          0.7007       0.7876     0.4802    0.5699               0.2993               0.2124                    0.3192  3477   3764  13960  1485
# 8       0.250          0.6769       0.8129     0.5032    0.5773               0.3231               0.1871                    0.2942  3359   3316  14408  1603
# 9       0.275          0.6520       0.8397     0.5323    0.5861               0.3480               0.1603                    0.2679  3235   2842  14882  1727
# 10      0.300          0.6336       0.8595     0.5580    0.5934               0.3664               0.1405                    0.2483  3144   2490  15234  1818
# 11      0.325          0.6179       0.8742     0.5790    0.5978               0.3821               0.1258                    0.2334  3066   2229  15495  1896
# 12      0.350          0.5955       0.8887     0.5996    0.5976               0.4045               0.1113                    0.2172  2955   1973  15751  2007
# 13      0.375          0.5742       0.9063     0.6317    0.6016               0.4258               0.0937                    0.1988  2849   1661  16063  2113
# 14      0.400          0.5486       0.9221     0.6636    0.6006               0.4514               0.0779                    0.1808  2722   1380  16344  2240
# 15      0.425          0.5262       0.9338     0.6898    0.5970               0.4738               0.0662                    0.1668  2611   1174  16550  2351
# 16      0.450          0.5103       0.9425     0.7128    0.5948               0.4897               0.0575                    0.1566  2532   1020  16704  2430
# 17      0.475          0.4948       0.9510     0.7388    0.5926               0.5052               0.0490                    0.1465  2455    868  16856  2507
# 18      0.500          0.4807       0.9566     0.7562    0.5877               0.5193               0.0434                    0.1390  2385    769  16955  2577

# INTERPRETAZIONE PRELIMINARE DELLE SOGLIE
#
# La soglia del 50% risulta poco adatta come scelta automatica nel contesto
# del credit risk: intercetta solo il 48.07% dei default effettivi, mentre
# il 51.93% rimane classificato come non-default.
#
# La riduzione della threshold aumenta il Recall dei default, ma comporta
# contemporaneamente un incremento dei False Positive.
#
# Alcuni esempi:
#
# - Threshold 0.15:
#   Recall = 79.48%
#   Specificity = 65.68%
#   False Positive Rate = 34.32%
#   High Risk Population = 44.20%
#
# - Threshold 0.25:
#   Recall = 67.69%
#   Specificity = 81.29%
#   False Positive Rate = 18.71%
#   High Risk Population = 29.42%
#
# - Threshold 0.375:
#   Recall = 57.42%
#   Specificity = 90.63%
#   False Positive Rate = 9.37%
#   High Risk Population = 19.88%
#
# Le diverse soglie rappresentano quindi differenti trade-off statistici
# tra intercettazione dei default e classificazione dei clienti performing
# come High Risk.
#
# In assenza di informazioni economiche su LGD, EAD, marginalità,
# pricing e Risk Appetite, tali scenari non vengono interpretati come
# vere policy creditizie, ma esclusivamente come analisi di sensitività
# rispetto al threshold decisionale.
"""
L'analisi delle soglie decisionali è stata condotta utilizzando probabilità
Out-of-Fold generate mediante Stratified K-Fold Cross Validation, evitando
pertanto di utilizzare il test set per la selezione della threshold.
I risultati mostrano chiaramente che la soglia convenzionale del 50% non
rappresenta una scelta appropriata automatica per il problema di credit risk.
Con threshold pari a 0.50, il modello presenta una specificity molto elevata
(95.66%), ma intercetta soltanto il 48.07% dei default effettivi, con un
False Negative Rate del 51.93%. In altri termini, più della metà dei soggetti
che successivamente risultano in default verrebbe classificata come
non-default utilizzando la soglia standard.
La progressiva riduzione della threshold aumenta sensibilmente la capacità
del modello di intercettare i default, ma determina contemporaneamente un
aumento dei falsi positivi. Ad esempio, con threshold pari a 0.20 il recall
sale al 72.79% e il False Negative Rate scende al 27.21%, ma il False Positive
Rate aumenta al 24.44% e circa il 35.02% della popolazione viene classificato 
come Default (classe positiva) dalla regola decisionale.
La threshold pari a 0.375 massimizza l'F1-score tra le soglie analizzate
(F1 = 0.6016), ma non viene interpretata automaticamente come soglia
economicamente ottimale. L'F1-score rappresenta infatti un compromesso
puramente statistico tra precision e recall e non incorpora il differente
costo economico associato a un False Negative rispetto a un False Positive.
La scelta definitiva della soglia decisionale richiederebbe informazioni
aggiuntive relative a LGD, EAD, margine atteso, costi operativi e risk
appetite dell'istituto. In assenza di tali informazioni, l'analisi viene
interpretata come studio del trade-off statistico tra capacità di intercettare
i default e classificazione dei clienti performing come high risk, evitando
di presentare una specifica threshold come policy creditizia economicamente
ottimale.
NOTA:
La threshold di classificazione analizzata in questa sezione non deve
essere confusa con i cut-off utilizzati successivamente per costruire
le Risk Grades A-F.

La Threshold Analysis studia una decisione binaria:

    PD < threshold  -> classe Non-Default
     PD >= threshold -> classe Default

Le Risk Grades rappresentano invece una segmentazione ordinale della
PD continua in differenti livelli di rischio.
Nel progetto non viene stabilita alcuna corrispondenza automatica tra
una determinata Risk Grade e una decisione di approvazione/rifiuto
del credito.
"""

# =============================================================================
# RISK DECILES - ANALISI PRELIMINARE SU OOF PD
# =============================================================================

risk_band_df = pd.DataFrame({
    "observed_default": y_train,
    "oof_pd": oof_pred_proba})

# 10 bande ordinate per PD
risk_band_df["risk_decile"] = pd.qcut(
    risk_band_df["oof_pd"],
    q=10,
    duplicates="drop")

risk_band_analysis = (
    risk_band_df
    .groupby("risk_decile", observed=True)
    .agg(
        observations=("observed_default", "size"),
        defaults=("observed_default", "sum"),
        min_pd=("oof_pd", "min"),
        max_pd=("oof_pd", "max"),
        mean_pd=("oof_pd", "mean"),
        observed_default_rate=("observed_default", "mean")
    )
    .reset_index())

risk_band_analysis["non_defaults"] = (
    risk_band_analysis["observations"]
    - risk_band_analysis["defaults"])

# Conversione in percentuale per leggibilità
for col in ["min_pd", "max_pd", "mean_pd", "observed_default_rate"]:
    risk_band_analysis[col] *= 100

print("=== OOF RISK DECILES ===")
print(
    risk_band_analysis.to_string(
        index=False,
        formatters={
            "min_pd": "{:.2f}%".format,
            "max_pd": "{:.2f}%".format,
            "mean_pd": "{:.2f}%".format,
            "observed_default_rate": "{:.2f}%".format}))
# === OOF RISK DECILES ===
#       risk_decile  observations  defaults min_pd max_pd mean_pd observed_default_rate  non_defaults
# (0.00274, 0.0262]          2270        47  0.37%  2.62%   1.80%                 2.07%          2223
#  (0.0262, 0.0425]          2268       120  2.62%  4.25%   3.41%                 5.29%          2148
#  (0.0425, 0.0628]          2268       164  4.25%  6.28%   5.22%                 7.23%          2104
#  (0.0628, 0.0888]          2269       230  6.28%  8.88%   7.51%                10.14%          2039
#   (0.0888, 0.122]          2268       270  8.88% 12.24%  10.49%                11.90%          1998
#    (0.122, 0.172]          2269       336 12.24% 17.18%  14.60%                14.81%          1933
#    (0.172, 0.245]          2268       404 17.18% 24.48%  20.29%                17.81%          1864
#    (0.245, 0.373]          2269       536 24.49% 37.29%  30.31%                23.62%          1733
#     (0.373, 0.62]          2268       921 37.29% 62.02%  47.67%                40.61%          1347
#     (0.62, 0.976]          2269      1934 62.03% 97.58%  77.39%                85.24%           335

"""
==============================================================================
OOF RISK DECILES - INTERPRETAZIONE
==============================================================================

L'analisi per decili delle probabilità di default Out-of-Fold consente di
valutare la capacità del modello di ordinare la popolazione secondo livelli
crescenti di rischio.

Il Default Rate osservato aumenta in maniera strettamente monotona lungo
tutti i decili di PD:

2.07% -> 5.29% -> 7.23% -> 10.14% -> 11.90% -> 14.81% ->
17.81% -> 23.62% -> 40.61% -> 85.24%.

Non si osservano quindi inversioni del ranking: ciascun decile successivo
presenta un Default Rate osservato superiore a quello precedente.

La separazione risulta particolarmente evidente agli estremi della
distribuzione. Nel decile a minor rischio il Default Rate osservato è pari
al 2.07%, mentre nel decile a maggior rischio raggiunge l'85.24%.

L'analisi fornisce quindi evidenza, a livello di Development Sample,
di una chiara capacità del modello di segmentare e ordinare i clienti
secondo livelli crescenti di rischio, coerentemente con i risultati
ottenuti attraverso AUC, Gini e KS.

Il confronto tra Mean Predicted PD e Observed Default Rate evidenzia inoltre
che ranking e calibrazione rappresentano due proprietà distinte del modello.

Pur mantenendo un ordinamento strettamente monotono del rischio, le PD
previste non coincidono perfettamente con i Default Rate osservati in tutti
i decili. In particolare, emergono differenze locali coerenti con la
miscalibration non lineare già osservata attraverso la Calibration Curve.

I decili vengono utilizzati in questa fase come strumento diagnostico per
verificare ranking e separazione del rischio.

La definizione di classi discrete di rischio viene affrontata
successivamente, costruendo Risk Grades basati su intervalli di PD e
verificandone la monotonicità e la stabilità sul Test Set.
"""
# =============================================================================
# POPULATION STABILITY INDEX (PSI)
# STEP 1 - STABILITA' DELLA DISTRIBUZIONE DELLE PD
# =============================================================================
#Population Stability Index (PSI) ci dice se la popolazione su cui applichiamo il modello
#è strutturalmente diversa da quella usata nello sviluppo. 
#L'idea è semplice. Se nel train il 10% dei clienti appartiene a una determinata 
#fascia di rischio e nel test è ancora circa il 10%, quella fascia è stabile. 
#Se invece passa, per esempio, dal 10% al 25%, abbiamo un cambiamento della composizione 
#della popolazione.
# === POPULATION STABILITY INDEX (PSI) - SOGLIE ORIENTATIVE ===
# Le soglie 0.10 e 0.25 vengono utilizzate comunemente come rule-of-thumb
# nelle analisi di monitoring, ma non rappresentano limiti regolamentari
# universali.
#
# Interpretazione orientativa:
#PSI < 0.10 -> nessuna evidenza di shift materiale
#
# 0.10 <= PSI < 0.25 -> possibile variazione della popolazione, da approfondire
#
# PSI >= 0.25 -> variazione potenzialmente rilevante, che richiede analisi
#                aggiuntive
#
# Il PSI deve sempre essere interpretato congiuntamente al contesto,
# alla numerosità del campione e alla natura della popolazione confrontata.

# 1. DEFINIZIONE DEI CUT-OFF SUL REFERENCE SAMPLE (TRAIN OOF)
# Calcoliamo i decili utilizzando SOLO le OOF PD del train
_, pd_bins = pd.qcut(
    oof_pred_proba,
    q=10,
    retbins=True,
    duplicates="drop")

# Estendiamo primo e ultimo estremo per assicurarci che qualsiasi
# PD del test possa essere assegnata a un bin.
pd_bins[0] = -np.inf
pd_bins[-1] = np.inf
print("=== CUT-OFF PD APPRESI SUL TRAIN ===")
print(pd_bins)
# === CUT-OFF PD APPRESI SUL TRAIN ===
# [      -inf 0.02619755 0.04249841 0.06276375 0.08876042 0.12237911
#  0.17179603 0.24484109 0.37293851 0.62027182        inf]


# 2. APPLICAZIONE DEGLI STESSI BIN A TRAIN E TEST
train_pd_band = pd.cut(
    oof_pred_proba,
    bins=pd_bins,
    include_lowest=True)

test_pd_band = pd.cut(
    y_test_pred_proba,
    bins=pd_bins,
    include_lowest=True)

train_distribution = (
    pd.Series(train_pd_band)
    .value_counts(normalize=True, sort=False))

test_distribution = (
    pd.Series(test_pd_band)
    .value_counts(normalize=True, sort=False))

psi_table = pd.DataFrame({
    "train_pct": train_distribution,
    "test_pct": test_distribution}).fillna(0)

print(psi_table)
# === POPULATION DISTRIBUTION AND PSI CALCULATION ===
#                   train_pct  test_pct
# (-inf, 0.0262]     0.100062  0.098015
# (0.0262, 0.0425]   0.099974  0.102849
# (0.0425, 0.0628]   0.099974  0.103157
# (0.0628, 0.0888]   0.100018  0.103055
# (0.0888, 0.122]    0.099974  0.094107
# (0.122, 0.172]     0.100018  0.091330
# (0.172, 0.245]     0.099974  0.099969
# (0.245, 0.373]     0.100018  0.102746
# (0.373, 0.62]      0.099974  0.101306
# (0.62, inf]        0.100018  0.103466
# ----------------------------------------------
# TOTAL PSI: 0.001667 -> STABILITÀ BUONA


# 3. CALCOLO DEL PSI

epsilon = 1e-6
# Protezione da eventuali percentuali pari a zero
psi_table["train_pct_adj"] = psi_table["train_pct"].clip(lower=epsilon)
psi_table["test_pct_adj"] = psi_table["test_pct"].clip(lower=epsilon)

psi_table["psi_component"] = (
    (psi_table["test_pct_adj"] - psi_table["train_pct_adj"])
    * np.log(
        psi_table["test_pct_adj"] /
        psi_table["train_pct_adj"]))

psi_total = psi_table["psi_component"].sum()

print("\n=== PSI TABLE - PD DISTRIBUTION ===")
print(psi_table)

print(f"\nPSI totale della PD: {psi_total:.6f}")

psi_display = psi_table[
    ["train_pct", "test_pct", "psi_component"]].copy()

psi_display["train_pct"] *= 100
psi_display["test_pct"] *= 100

print(
    psi_display.to_string(
        formatters={
            "train_pct": "{:.2f}%".format,
            "test_pct": "{:.2f}%".format,
            "psi_component": "{:.6f}".format}))
# === POPULATION STABILITY INDEX (PSI) SUMMARY ===
#                   train_pct test_pct psi_component
# (-inf, 0.0262]      10.01%    9.80%      0.000042
# (0.0262, 0.0425]    10.00%   10.28%      0.000082
# (0.0425, 0.0628]    10.00%   10.32%      0.000100
# (0.0628, 0.0888]    10.00%   10.31%      0.000091
# (0.0888, 0.122]     10.00%    9.41%      0.000355
# (0.122, 0.172]      10.00%    9.13%      0.000789
# (0.172, 0.245]      10.00%   10.00%      0.000000
# (0.245, 0.373]      10.00%   10.27%      0.000073
# (0.373, 0.62]       10.00%   10.13%      0.000018
# (0.62, inf]         10.00%   10.35%      0.000117
# --------------------------------------------------
# TOTAL PSI: 0.001667 -> STABILITÀ BUONA
"""
POPULATION STABILITY INDEX (PSI) - PD DISTRIBUTION
Il Population Stability Index è stato utilizzato per confrontare la
distribuzione delle probabilità di default tra il development sample
(Train) e il campione hold-out (Test).
I cut-off delle classi sono stati determinati esclusivamente sulle
OOF PD del Train e successivamente congelati e applicati al Test,
evitando di ridefinire i quantili sulla popolazione di confronto.
Il PSI complessivo risulta pari a:
PSI = 0.00167
Il valore è estremamente contenuto e non evidenzia variazioni materiali
nella distribuzione delle PD tra Train e Test secondo le soglie
orientative adottate. Nessuna singola fascia
mostra inoltre uno spostamento rilevante nella propria quota di
popolazione.
Il risultato non evidenzia quindi un population shift materiale tra
Development Sample e hold-out Test Set secondo il PSI e le soglie
orientative adottate.

LIMITAZIONE:
Train e Test derivano da uno split casuale stratificato della medesima
popolazione. Il PSI calcolato in questa analisi misura pertanto la
sample stability e non costituisce evidenza di stabilità temporale
del modello.
Una vera analisi di temporal stability richiederebbe un campione
Out-of-Time (OOT), non disponibile nel dataset utilizzato.
"""
# =============================================================================
# FEATURE STABILITY ANALYSIS - PSI TRAIN vs TEST
# =============================================================================

BINNING_OBJECTS_FINAL = {
    "loan_percent_income": optb_percent_income,
    "person_income": optb_income,
    "person_home_ownership": optb_home,
    "cb_person_default_on_file": optb_default,
    "loan_intent": optb_intent,
    "loan_amnt": optb_loan_amnt,
    "person_emp_length": optb_emp_length}

def calculate_feature_psi(
    X_train_raw,
    X_test_raw,
    feature,
    binning_object,
    epsilon=1e-6
):
    """
    Calcola il Population Stability Index (PSI) di una feature
    confrontando Train e Test sugli stessi bin appresi sul Train.
    """
    # 1. Assegnazione ai bin usando il binning già fittato sul Train

    train_bins = binning_object.transform(
        X_train_raw[feature],
        metric="bins")

    test_bins = binning_object.transform(
        X_test_raw[feature],
        metric="bins")

    # 2. Distribuzioni relative

    train_dist = (
        pd.Series(train_bins)
        .value_counts(normalize=True))

    test_dist = (
        pd.Series(test_bins)
        .value_counts(normalize=True))

    # Uniamo tutte le categorie/bin presenti
    all_bins = train_dist.index.union(test_dist.index)

    train_dist = train_dist.reindex(all_bins, fill_value=0)
    test_dist = test_dist.reindex(all_bins, fill_value=0)

    # 3. Tabella PSI

    psi_table = pd.DataFrame({
        "train_pct": train_dist,
        "test_pct": test_dist})

    psi_table["train_pct_adj"] = (
        psi_table["train_pct"].clip(lower=epsilon))

    psi_table["test_pct_adj"] = (
        psi_table["test_pct"].clip(lower=epsilon))

    psi_table["psi_component"] = (
        (psi_table["test_pct_adj"] - psi_table["train_pct_adj"])
        *
        np.log(
            psi_table["test_pct_adj"]
            / psi_table["train_pct_adj"]))

    psi_total = psi_table["psi_component"].sum()

    return psi_total, psi_table


# PSI PER TUTTE LE FEATURE
feature_psi_results = []
feature_psi_details = {}

for feature, binning_object in BINNING_OBJECTS_FINAL.items():

    psi_value, psi_detail = calculate_feature_psi(
        X_train_raw=X_train,
        X_test_raw=X_test,
        feature=feature,
        binning_object=binning_object)

    feature_psi_results.append({
        "feature": feature,
        "PSI": psi_value})

    # Salviamo anche il dettaglio per eventuali approfondimenti
    feature_psi_details[feature] = psi_detail


feature_psi_df = (
    pd.DataFrame(feature_psi_results)
    .sort_values("PSI", ascending=False)
    .reset_index(drop=True))

print("=== FEATURE STABILITY - PSI TRAIN vs TEST ===")
print(feature_psi_df.to_string(index=False))
# === FEATURE STABILITY - PSI TRAIN vs TEST ===
#                   feature       PSI
#                 loan_amnt  0.001479
#             person_income  0.001129
#         person_emp_length  0.001095
#       loan_percent_income  0.000605
#               loan_intent  0.000556
#     person_home_ownership  0.000185
# cb_person_default_on_file  0.000150


def classify_psi(psi):
    """
    Classificazione orientativa del PSI.
    Le soglie 0.10 / 0.25 sono rule-of-thumb di monitoring
    e non limiti regolamentari universali.
    """

    if psi < 0.10:
        return "No material shift"

    elif psi < 0.25:
        return "Potential shift - Investigate"

    else:
        return "Material shift - Investigate"


feature_psi_df["interpretation"] = (
    feature_psi_df["PSI"].apply(classify_psi))

print("\n=== FEATURE PSI SUMMARY ===")
print(feature_psi_df.to_string(index=False))
# === FEATURE PSI SUMMARY ===
#                   feature       PSI    interpretation
#                 loan_amnt  0.001479  No material shift
#             person_income  0.001129  No material shift
#         person_emp_length  0.001095  No material shift
#       loan_percent_income  0.000605  No material shift
#               loan_intent  0.000556  No material shift
#     person_home_ownership  0.000185  No material shift
# cb_person_default_on_file  0.000150  No material shift
"""
==============================================================================
FEATURE STABILITY ANALYSIS - PSI
Il Population Stability Index viene calcolato per ciascuna delle sette
feature del modello confrontando Training Set e Test Set.
Per ogni variabile vengono utilizzati gli stessi bin definiti tramite
Optimal Binning sul Training Set e successivamente applicati al Test Set.
Il confronto viene quindi effettuato sulle stesse regioni della feature
effettivamente utilizzate dalla scorecard.

RISULTATI

loan_amnt                     PSI = 0.001479
person_income                 PSI = 0.001129
person_emp_length             PSI = 0.001095
loan_percent_income           PSI = 0.000605
loan_intent                   PSI = 0.000556
person_home_ownership         PSI = 0.000185
cb_person_default_on_file     PSI = 0.000150

Tutti i valori risultano ampiamente inferiori alla soglia orientativa di
0.10 e non evidenziano variazioni materiali nella composizione delle
singole feature tra Training e Test Set.
La variabile con PSI relativamente più elevato è loan_amnt, con un valore
pari a circa 0.00148, comunque estremamente contenuto.
Le evidenze sulle singole feature risultano quindi coerenti con il PSI
complessivo della distribuzione delle PD, pari a circa 0.00167.

LIMITAZIONE
Training e Test Set derivano da uno split casuale della stessa popolazione.
Questa analisi misura quindi la stabilità campionaria interna al dataset
disponibile e non una vera stabilità temporale.
La valutazione di population drift attraverso differenti periodi economici
richiederebbe un campione Out-of-Time, non disponibile nel dataset pubblico
utilizzato.
"""
# =============================================================================
# CREDIT SCORECARD - SCALING PARAMETERS
# =============================================================================
"""
Il modello logistico produce direttamente una Probability of Default (PD).
Per rendere il risultato più facilmente interpretabile in forma di credit
score, la scala delle probabilità viene trasformata in una scala a punti.
La trasformazione è monotona: a PD più elevate corrispondono score più bassi,
mentre a PD più contenute corrispondono score più elevati.
Per definire la scala vengono adottati tre parametri convenzionali:

    Base Score = 600
    Base Odds  = 50:1 (Good:Bad)
    PDO        = 20 punti

Questi valori NON sono stimati dal dataset e NON rappresentano soglie
regolamentari. Sono parametri di scaling scelti per costruire una scala
di score facilmente interpretabile.
Base Odds = 50:1 significa che al Base Score di 600 vengono associati odds
Good:Bad pari a 50 clienti non-default per ogni cliente default.
La PD corrispondente è quindi:

    PD = 1 / (1 + 50) = 1.9608%

Il PDO (Points to Double the Odds) pari a 20 significa invece che un aumento
di 20 punti dello score raddoppia gli odds Good:Bad e quindi identifica un
profilo relativamente meno rischioso.
Ad esempio:
    Score 600 -> Odds  50:1
    Score 620 -> Odds 100:1
    Score 640 -> Odds 200:1

Viceversa: Score580 -> Odds 25:1

La scelta di 600 / 50:1 / PDO 20 ha quindi esclusivamente la funzione di
definire la scala numerica della scorecard e non modifica il ranking o le
PD generate dal modello logistico.
"""
# Score associato alle Base Odds
BASE_SCORE = 600

# Good:Bad odds associate al Base Score
BASE_ODDS = 50

# Points to Double the Odds
PDO = 20

# Fattore di scala
FACTOR = PDO / np.log(2)

# Offset della scorecard
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

# PD corrispondente alle Base Odds
BASE_PD = 1 / (1 + BASE_ODDS)

print("=== SCORECARD SCALING PARAMETERS ===")
print(f"Base Score: {BASE_SCORE}")
print(f"Base Odds (Good:Bad): {BASE_ODDS}:1")
print(f"Base PD: {BASE_PD:.4%}")
print(f"PDO: {PDO}")
print(f"Factor: {FACTOR:.4f}")
print(f"Offset: {OFFSET:.4f}")
# === SCORECARD SCALING PARAMETERS ===
# Base Score:          600
# Base Odds (Good:Bad): 50:1
# Base PD:             1.9608%
# PDO:                 20
# Factor:              28.8539
# Offset:              487.1229
"""
Dai parametri di scaling vengono ricavati:

    Factor = PDO / ln(2)
           = 28.8539

    Offset = Base Score - Factor * ln(Base Odds)
           = 487.1229

La relazione tra PD e score può quindi essere espressa come:

    Score = Offset + Factor * ln((1 - PD) / PD)

dove (1 - PD) / PD rappresenta gli odds Good:Bad.

Di conseguenza, lo score è una trasformazione monotona della PD:
non introduce nuova informazione predittiva, ma rappresenta il rischio
stimato dal modello su una scala a punti più facilmente interpretabile.
"""
# VERIFICA DELLO SCALING
score_check = (
    OFFSET
    + FACTOR * np.log((1 - BASE_PD) / BASE_PD))
print(f"Score corrispondente alla Base PD: {score_check:.2f}")
#Score corrispondente alla Base PD: 600.00
#una PD pari alla Base PD (1.9608%) deve produrre esattamente
#il Base Score definito dalla scala, cioè 600 punti.

# CALCOLO CREDIT SCORE - TEST SET
credit_score_test = (
    OFFSET
    + FACTOR * np.log(
        (1 - y_test_pred_proba) / y_test_pred_proba))

score_results_test = pd.DataFrame({
    "actual_default": y_test.values,
    "predicted_pd": y_test_pred_proba,
    "credit_score": credit_score_test})
print(score_results_test.head(10))
# === SAMPLE OF SCORING RESULTS ===
#    actual_default  predicted_pd  credit_score
# 0               0      0.196427    527.771621
# 1               0      0.297895    511.860540
# 2               0      0.126967    542.754650
# 3               1      0.313557    509.731081
# 4               1      0.341453    506.074913
# 5               1      0.119698    544.694797
# 6               1      0.817167    443.920830
# 7               0      0.021319    597.535331
# 8               1      0.169209    533.036424
# 9               1      0.391658    499.828590

print("\n=== SCORE DISTRIBUTION ===")
print(
    score_results_test["credit_score"]
    .describe(percentiles=[0.01, 0.05, 0.10, 0.25,
                           0.50, 0.75, 0.90, 0.95, 0.99]).round(2))
# === SCORE DISTRIBUTION ===
# count    9723.00
# mean      537.80
# std        45.26
# min       377.06
# 1%        419.95
# 5%        449.73
# 10%       471.85
# 25%       511.22
# 50%       544.19
# 75%       571.24
# 90%       591.01
# 95%       601.96
# 99%       616.91
# max       644.03

print("\nCorrelazione Score-PD:",
      score_results_test[
          ["credit_score", "predicted_pd"]].corr().iloc[0, 1])
#Correlazione Score-PD: -0.9529323901305509

# =============================================================================
# SCORE-PD MONOTONICITY CHECK
# =============================================================================

from scipy.stats import spearmanr

pearson_corr = np.corrcoef(
    y_test_pred_proba,
    credit_score_test)[0, 1]

spearman_corr, _ = spearmanr(
    y_test_pred_proba,
    credit_score_test)

print("\n=== SCORE-PD MONOTONICITY CHECK ===")
print(f"Pearson correlation:  {pearson_corr:.6f}")
print(f"Spearman correlation: {spearman_corr:.6f}")
#=== SCORE-PD MONOTONICITY CHECK ===
#Pearson correlation:  -0.952932
#Spearman correlation: -1.000000

"""
CREDIT SCORECARD - DEFINIZIONE, SCALING E INTERPRETAZIONE
Dopo aver sviluppato e validato il modello di Probability of Default (PD),
si procede alla costruzione della Credit Scorecard.
La regressione logistica produce direttamente una probabilità di default per
ciascun cliente. Sebbene la PD sia la misura fondamentale del rischio, in
ambito creditizio può essere utile rappresentare lo stesso livello di rischio
attraverso uno score: valori elevati dello score identificano clienti meno
rischiosi, mentre valori bassi identificano clienti con maggiore probabilità
di default.
La costruzione della scorecard NON rappresenta quindi lo sviluppo di un nuovo
modello. Si tratta esclusivamente di una trasformazione monotona dell'output
del modello logistico:

    PD  <-->  Odds  <-->  Credit Score

Di conseguenza, l'ordinamento dei clienti per rischio e le metriche di
discriminazione basate sul ranking, quali AUC, Gini e KS, non vengono
modificate dalla trasformazione.

La Probability of Default sottostante rimane inoltre invariata: lo score
costituisce esclusivamente una rappresentazione alternativa e monotona
della stessa stima di rischio.

1) GOOD:BAD ODDS
La scorecard viene costruita utilizzando le Good:Bad Odds, definite come:

    Odds = P(Non Default) / P(Default)
         = (1 - PD) / PD
Odds elevate indicano quindi un cliente relativamente sicuro.
Ad esempio, Good:Bad Odds pari a 50:1 significano che, per ogni default,
si considerano 50 non-default. La PD equivalente è:
    PD = 1 / (1 + Odds)
       = 1 / 51
       = 1.9608%
Pertanto: Good:Bad Odds = 50:1  <-->  PD = 1.9608%

2) PARAMETRI DI SCALING
Per rappresentare il rischio su una scala di punti vengono adottati i
seguenti parametri:
Base Score = 600
Base Odds  = 50:1
PDO        = 20
La scelta di Base Score = 600 e Base Odds = 50:1 è una CONVENZIONE DI
SCALING e non deriva dalla distribuzione del dataset o da una stima del
modello.
In particolare, NON significa che la PD media del portafoglio sia 1.96%.
Il default rate osservato nel dataset è infatti circa 21.87%.

La convenzione stabilisce semplicemente che:
Score = 600  <-->  Good:Bad Odds = 50:1  <-->  PD = 1.9608%
Avremmo potuto utilizzare una parametrizzazione differente senza modificare
in alcun modo le PD stimate o la capacità discriminante del modello.

3) POINTS TO DOUBLE THE ODDS (PDO)
Il parametro PDO (Points to Double the Odds) viene fissato pari a 20.
Ciò significa che ogni incremento di 20 punti dello score determina il
raddoppio delle Good:Bad Odds.
Ad esempio:
    Score 560  ->  Odds 12.5:1
    Score 580  ->  Odds 25:1
    Score 600  ->  Odds 50:1
    Score 620  ->  Odds 100:1
    Score 640  ->  Odds 200:1
Pertanto, aumentando lo score aumenta la solidità creditizia del cliente
e diminuisce la corrispondente probabilità di default.


4) FORMULA DI TRASFORMAZIONE
La trasformazione dalla PD al Credit Score è:

Score = Offset + Factor * ln((1 - PD) / PD)

dove: Factor = PDO / ln(2)

Offset = Base Score - Factor * ln(Base Odds)

Con i parametri scelti:
Factor = 28.8539
Offset = 487.1229

La verifica matematica dello scaling restituisce:
PD = 1.9608%  ->  Score = 600.00
confermando la corretta implementazione della scala.

5) DISTRIBUZIONE DEL CREDIT SCORE SUL TEST SET
Applicando la trasformazione alle PD prodotte dal modello sul test set,
si ottiene la seguente distribuzione:

    Minimo:          377.06
    1° percentile:   419.95
    5° percentile:   449.73
    10° percentile:  471.85
    25° percentile:  511.22
    Mediana:         544.19
    Media:           537.80
    75° percentile:  571.24
    90° percentile:  591.01
    95° percentile:  601.96
    99° percentile:  616.91
    Massimo:         644.03
La media dello score (537.8) è inferiore al Base Score di 600, risultato
coerente con le caratteristiche del campione.
Infatti, 600 punti rappresentano per costruzione una PD molto bassa
(1.96%), mentre il default rate osservato nel dataset è significativamente
più elevato (circa 21.87%). Il Base Score non deve quindi essere interpretato
come lo score del "cliente medio", ma esclusivamente come punto di riferimento
della scala.

6) RELAZIONE TRA CREDIT SCORE E PD
Sul Test Set la correlazione di Pearson tra Credit Score e PD stimata è:
Corr(Score, PD) = -0.953
Il segno fortemente negativo è coerente con la costruzione della scorecard:
PD aumenta    -> Credit Score diminuisce
PD diminuisce -> Credit Score aumenta
La correlazione Pearson non è pari a -1 perché la relazione tra Score e PD
non è lineare. Lo score è infatti una trasformazione dei log-odds:
Score = Offset + Factor * ln((1 - PD) / PD)
Per verificare direttamente la monotonicità della trasformazione viene
calcolata anche la correlazione di rango di Spearman:
Spearman(Score, PD) = -1.000
Il valore pari a -1 conferma che la trasformazione preserva perfettamente
il ranking del modello in senso inverso: a una PD maggiore corrisponde
sempre uno score inferiore e viceversa.
La trasformazione PD -> Score modifica quindi esclusivamente la scala di
rappresentazione del rischio, senza alterare l'ordinamento dei clienti.

7) CONCLUSIONE
La Credit Scorecard consente quindi di trasformare le probabilità di default
prodotte dal modello logistico in una scala di punti più intuitiva e
facilmente comunicabile.
I parametri Base Score, Base Odds e PDO definiscono esclusivamente la
scala di rappresentazione e NON modificano:
    - le probabilità di default sottostanti;
    - il ranking dei clienti;
    - AUC e Gini;
    - KS;
    - il potere discriminante del modello.

La calibrazione continua invece a essere valutata sulla PD prodotta
dalla regressione logistica, rispetto alla quale il Credit Score
rappresenta una trasformazione deterministica e monotona.

Il modello sottostante rimane esattamente la regressione logistica WoE
precedentemente sviluppata e validata.
Il passaggio successivo consiste nella decomposizione dello score complessivo
nei contributi delle singole caratteristiche:

    Credit Score
        = Base Points
        + Points(person_income)
        + Points(loan_percent_income)
        + Points(loan_amnt)
        + Points(person_home_ownership)
        + Points(cb_person_default_on_file)
        + Points(loan_intent)
        + Points(person_emp_length)

In questo modo sarà possibile passare da una semplice trasformazione
PD -> Score a una vera Credit Scorecard interpretabile, nella quale ogni
bin WoE contribuirà con un determinato numero di punti allo score finale
del cliente.
"""
# =============================================================================
# DECOMPOSIZIONE DELLA SCORECARD
# =============================================================================
#si procede con decomposizione della scorecard in punti. Questo è il passaggio in cui 
#il modello diventa realmente leggibile, dove ogni cliente avrà:
#            BasePoints                  FeaturePoints_j
#      /───────────────────\         /─────────────────────\
#     │                     │       │                       │
#     ▼                     ▼       ▼                       ▼
# Score = (Offset - Factor*β0)  +   ∑  (-Factor * βj * WoEj)
#                                   j
#quindi: Score= BasePoints + somma dei punti delle 7 feature
# =============================================================================
# SCORECARD SCALING PARAMETERS
# =============================================================================

# Parametri scelti per la scorecard
BASE_SCORE = 600
BASE_ODDS = 50       # Good : Bad = 50 : 1
PDO = 20             # Points to Double the Odds

# Conversione Base Odds -> Base PD
BASE_PD = 1 / (1 + BASE_ODDS)

# Parametri di scaling
factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)

print("=== SCORECARD SCALING PARAMETERS ===")
print(f"Base Score: {BASE_SCORE}")
print(f"Base Odds (Good:Bad): {BASE_ODDS}:1")
print(f"Base PD: {BASE_PD:.4%}")
print(f"PDO: {PDO}")
print(f"Factor: {factor:.4f}")
print(f"Offset: {offset:.4f}")
#=== SCORECARD SCALING PARAMETERS ===
#Base Score: 600
#Base Odds (Good:Bad): 50:1
#Base PD: 1.9608%
#PDO: 20
#Factor: 28.8539
#Offset: 487.1229

# SCORECARD - BASE POINTS
# Intercetta del modello logistico definitivo
INTERCEPT = log_reg.intercept_[0]
# Componente costante dello score
BASE_POINTS = OFFSET - FACTOR * INTERCEPT

print("=== SCORECARD BASE POINTS ===")
print(f"Logit Intercept: {INTERCEPT:.6f}")
print(f"Base Points:     {BASE_POINTS:.2f}")
# === SCORECARD BASE POINTS ===
# Logit Intercept: -1.311198
# Base Points:     524.96
#È importante distinguere il Base Score dai Base Points.
#Il Base Score pari a 600 è un parametro convenzionale utilizzato per
#definire la scala della scorecard. Per costruzione:
#     Score = 600
#     <-> Good:Bad Odds = 50:1
#     <-> PD = 1.9608%
#
# Il Base Score non rappresenta quindi una componente che viene aggiunta
# allo score di ciascun cliente.
# I Base Points, pari a 524.96, derivano invece dall'intercetta del modello
# logistico e dai parametri di scaling:
#Base Points = Offset - Factor * Intercept
# Con:
#     Offset    = 487.1229
#     Factor    = 28.8539
#     Intercept = -1.311198
#
# si ottiene: Base Points = 524.96
#
# Lo score individuale può quindi essere decomposto come:
#Total Score = Base Points + somma dei Feature Points
#
# dove: Feature Points_j = -Factor * Beta_j * WoE_j
#
# I Base Points sono uguali per tutte le osservazioni, mentre i Feature
# Points dipendono dai bin WoE in cui ricadono le caratteristiche del
# singolo cliente.
# Questa decomposizione non modifica la PD o il ranking del modello:
# rappresenta semplicemente la stessa funzione logistica in una forma
# additiva e direttamente interpretabile in termini di punti.

# SCORECARD - FEATURE POINTS SUL TEST SET
X_test_points = pd.DataFrame(index=X_test_woe.index)

for i, feature in enumerate(X_test_woe.columns):

    beta = log_reg.coef_[0][i]

    X_test_points[feature] = (
        -FACTOR
        * beta
        * X_test_woe[feature])

print("=== FEATURE POINTS - PRIME 5 OSSERVAZIONI ===")
print(X_test_points.head())
# === FEATURE POINTS - PRIME 5 OSSERVAZIONI ===
#         loan_percent_income  person_income  person_home_ownership  cb_person_default_on_file  loan_intent  loan_amnt  person_emp_length
# 11436              6.891575      10.731090             -13.181991                   6.990262   -10.073151   3.147107          -1.689332
# 10788              3.521063       0.466518             -13.181991                   6.990262   -13.066702   3.147107          -0.971778
# 14954              6.891575      26.933942              17.489136                 -25.312767     5.030882 -14.458956           1.224777
# 9709               3.521063      -6.597569             -13.181991                   6.990262   -10.073151   3.147107           0.969299
# 11427              4.974689       1.863419             -13.181991                 -25.312767    11.014344   3.147107          -1.385949

# SCORECARD - TOTAL SCORE
X_test_points["base_points"] = BASE_POINTS

feature_columns = list(X_test_woe.columns)

X_test_points["total_score"] = (
    BASE_POINTS
    + X_test_points[feature_columns].sum(axis=1))

print(
    X_test_points[
        ["base_points", "total_score"]
    ].head())
# === SCORECARD TOTAL SCORES - PRIME 5 OSSERVAZIONI ===
#         base_points  total_score
# 11436    524.956061   527.771621
# 10788    524.956061   511.860540
# 14954    524.956061   542.754650
# 9709     524.956061   509.731081
# 11427    524.956061   506.074913

# SCORECARD CONSISTENCY CHECK
score_from_pd = pd.Series(
    credit_score_test,
    index=X_test_woe.index)

score_from_points = X_test_points["total_score"]
difference = score_from_points - score_from_pd

print("=== SCORECARD CONSISTENCY CHECK ===")
print(f"Max absolute difference:  {np.abs(difference).max():.10f}")
print(f"Mean absolute difference: {np.abs(difference).mean():.10f}")
#=== SCORECARD CONSISTENCY CHECK ===
#Max absolute difference:  0.0000000000
#Mean absolute difference: 0.0000000000

# SCORECARD - ESEMPIO DI SCOMPOSIZIONE DI UN CLIENTE (11436)
customer_idx = X_test_points.index[0]
customer_breakdown = pd.DataFrame({
    "feature": feature_columns,
    "woe": X_test_woe.loc[customer_idx, feature_columns].values,
    "beta": [
        log_reg.coef_[0][i]
        for i in range(len(feature_columns))
    ],
    "points": X_test_points.loc[
        customer_idx, feature_columns
    ].values})

print("=== CUSTOMER SCORE BREAKDOWN ===")
print(customer_breakdown.to_string(index=False))

print(f"\nBase Points:   {BASE_POINTS:.2f}")
print(
    f"Feature Points: "
    f"{X_test_points.loc[customer_idx, feature_columns].sum():.2f}")
print(
    f"TOTAL SCORE:   "
    f"{X_test_points.loc[customer_idx, 'total_score']:.2f}")
# === CUSTOMER SCORE BREAKDOWN ===
#                   feature       woe      beta     points
#       loan_percent_income  0.284292 -0.840135   6.891575
#             person_income  0.460259 -0.808048  10.731090
#     person_home_ownership -0.507197 -0.900741 -13.181991
# cb_person_default_on_file  0.209416 -1.156857   6.990262
#               loan_intent -0.268502 -1.300208 -10.073151
#                 loan_amnt  0.119040 -0.916249   3.147107
#         person_emp_length -0.338081 -0.173177  -1.689332
#
# Base Points:    524.96
# Feature Points: 2.82
# TOTAL SCORE:    527.77
"""
DECOMPOSIZIONE DEL CREDIT SCORE E CONSISTENCY CHECK
La regressione logistica WoE è stata trasformata in una scorecard additiva,
nella quale lo score complessivo di ciascun cliente può essere espresso come:

    Credit Score = Base Points + somma dei Feature Points

I Base Points rappresentano la componente costante dello score e derivano
dall'intercetta della regressione logistica:
Base Points = Offset - Factor * Intercept
Con un'intercetta pari a -1.3112 si ottengono:
Base Points = 524.96

Per ciascuna caratteristica del cliente, il contributo allo score viene
invece calcolato come:
Feature Points_j = -Factor * Beta_j * WoE_j
In questo modo ogni bin WoE delle variabili utilizzate dal modello produce
un contributo positivo o negativo allo score complessivo.
Poiché nel modello finale tutti i coefficienti logistici risultano negativi,
un WoE positivo genera un contributo positivo allo score, mentre un WoE
negativo genera un contributo negativo.

La correttezza dell'implementazione è stata verificata calcolando il Credit
Score attraverso due procedure indipendenti:
1. trasformazione diretta della PD stimata:
Score = Offset + Factor * ln((1-PD)/PD)

2. ricostruzione additiva:
Score = Base Points + somma dei Feature Points

Il confronto restituisce:
Max absolute difference  = 0.0000000000
Mean absolute difference = 0.0000000000
I due metodi producono quindi esattamente lo stesso risultato, confermando
la piena coerenza matematica tra regressione logistica, trasformazione WoE,
PD stimata e Credit Score.
"""
# =============================================================================
# CUSTOMER SCORE EXPLAINABILITY
# Valore originale -> Bin -> WoE -> Beta -> Points -> Total Score
# =============================================================================

# 1. PARAMETRI SCORECARD
BASE_SCORE = 600
BASE_ODDS = 50
PDO = 20

BASE_PD = 1 / (1 + BASE_ODDS)

FACTOR = PDO / np.log(2)
OFFSET = BASE_SCORE - FACTOR * np.log(BASE_ODDS)

# Intercetta del modello logistico definitivo
INTERCEPT = log_reg.intercept_[0]

# Base Points della scorecard
BASE_POINTS = OFFSET - FACTOR * INTERCEPT
print("=== SCORECARD PARAMETERS ===")
print(f"Base Score:    {BASE_SCORE}")
print(f"Base Odds:     {BASE_ODDS}:1")
print(f"Base PD:       {BASE_PD:.4%}")
print(f"PDO:           {PDO}")
print(f"Factor:        {FACTOR:.4f}")
print(f"Offset:        {OFFSET:.4f}")
print(f"Intercept:     {INTERCEPT:.6f}")
print(f"Base Points:   {BASE_POINTS:.2f}")
# === SCORECARD PARAMETERS ===
# Base Score:    600
# Base Odds:     50:1
# Base PD:       1.9608%
# PDO:           20
# Factor:        28.8539
# Offset:        487.1229
# Intercept:     -1.311198
# Base Points:   524.96

# 2. OGGETTI DI BINNING DEL MODELLO DEFINITIVO
BINNING_OBJECTS_FINAL = {
    "loan_percent_income": optb_percent_income,
    "person_income": optb_income,
    "person_home_ownership": optb_home,
    "cb_person_default_on_file": optb_default,
    "loan_intent": optb_intent,
    "loan_amnt": optb_loan_amnt,
    "person_emp_length": optb_emp_length,}


# 3. COEFFICIENTI DEL MODELLO
BETA_DICT = dict(
    zip(
        X_train_woe.columns,
        log_reg.coef_[0]))

# 4. SELEZIONE DEL CLIENTE DI ESEMPIO
# 11436 è semplicemente l'indice della riga nel DataFrame,
# NON un customer ID reale.
customer_idx = 11436

# Controllo che l'indice sia effettivamente presente nel Test Set
if customer_idx not in X_test.index:
    raise ValueError(
        f"L'indice {customer_idx} non è presente in X_test.")

# Valori grezzi del cliente
customer_raw = X_test.loc[customer_idx]

# Valori WoE già trasformati
customer_woe = X_test_woe.loc[customer_idx]

# 5. RECUPERO DEL BIN DI APPARTENENZA
customer_bins = {}

for feature, binning_object in BINNING_OBJECTS_FINAL.items():

    raw_value = customer_raw[feature]

    customer_bins[feature] = binning_object.transform(
        np.array([raw_value]),
        metric="bins"
    )[0]

# 6. COSTRUZIONE DEL BREAKDOWN DELLO SCORE
customer_breakdown_rows = []

for feature in X_train_woe.columns:

    raw_value = customer_raw[feature]
    bin_value = customer_bins[feature]
    woe_value = float(customer_woe[feature])
    beta = float(BETA_DICT[feature])

    # Formula dei punti associati alla singola feature
    points = -FACTOR * beta * woe_value

    customer_breakdown_rows.append({
        "feature": feature,
        "raw_value": raw_value,
        "bin": bin_value,
        "woe": woe_value,
        "beta": beta,
        "points": points})

customer_breakdown_complete = pd.DataFrame(
    customer_breakdown_rows)


# 7. SCORE TOTALE
feature_points_customer = (
    customer_breakdown_complete["points"].sum())

customer_total_score = (
    BASE_POINTS + feature_points_customer)

# 8. PD DEL CLIENTE E SCORE CALCOLATO DIRETTAMENTE DALLA PD
customer_position = X_test.index.get_loc(customer_idx)

customer_pd = float(
    y_test_pred_proba[customer_position])

customer_score_from_pd = (
    OFFSET
    + FACTOR
    * np.log(
        (1 - customer_pd) / customer_pd ))


# 9. CONSISTENCY CHECK
score_difference = abs(
    customer_total_score
    - customer_score_from_pd)

# 10. OUTPUT
print("\n=== CUSTOMER SCORE EXPLAINABILITY ===")
print(
    customer_breakdown_complete.to_string(
        index=False,
        formatters={
            "woe": "{:.6f}".format,
            "beta": "{:.6f}".format,
            "points": "{:+.2f}".format}))
# === CUSTOMER SCORE EXPLAINABILITY ===
#
#                   feature raw_value                  bin       woe      beta points
#       loan_percent_income      0.16         [0.16, 0.18)  0.284292 -0.840135  +6.89
#             person_income     62000 [59736.00, 79993.50)  0.460259 -0.808048 +10.73
#     person_home_ownership      RENT     ['RENT' 'OTHER'] -0.507197 -0.900741 -13.18
# cb_person_default_on_file         N                ['N']  0.209416 -1.156857  +6.99
#               loan_intent   MEDICAL          ['MEDICAL'] -0.268502 -1.300208 -10.07
#                 loan_amnt     10000  [8262.50, 10587.50)  0.119040 -0.916249  +3.15
#         person_emp_length       0.0         (-inf, 0.50) -0.338081 -0.173177  -1.69

print("\n=== CUSTOMER SCORE SUMMARY ===")
print(f"Index osservazione:      {customer_idx}")
print(f"Predicted PD:            {customer_pd:.4%}")
print(f"Base Points:             {BASE_POINTS:.2f}")
print(f"Feature Points:          {feature_points_customer:+.2f}")
print(f"Total Score da Points:   {customer_total_score:.2f}")
print(f"Total Score da PD:       {customer_score_from_pd:.2f}")
print(f"Difference:              {score_difference:.10f}")
# === CUSTOMER SCORE SUMMARY ===
# Index osservazione:      11436
# Predicted PD:            19.6427%
# Base Points:             524.96
# Feature Points:          +2.82
# Total Score da Points:   527.77
# Total Score da PD:       527.77
# Difference:              0.0000000000

# Controllo automatico
if score_difference < 1e-8:
    print("\nCHECK: Scorecard matematicamente coerente.")
else:
    print("\nATTENZIONE: esiste una differenza tra i due score.")
#CHECK: Scorecard matematicamente coerente.

"""
CUSTOMER SCORE EXPLAINABILITY
La decomposizione dello score consente di ricostruire il punteggio di un
singolo cliente partendo direttamente dalle sue caratteristiche.
Per ciascuna feature vengono mostrati:
    - il valore originale del cliente;
    - il bin della scorecard in cui il valore ricade;
    - il relativo WoE;
    - il coefficiente Beta della regressione logistica;
    - il contributo in punti allo score finale.

Per l'osservazione analizzata, lo score viene ricostruito come:

    Base Points                                      524.96

    loan_percent_income                               +6.89
    person_income                                    +10.73
    person_home_ownership                            -13.18
    cb_person_default_on_file                         +6.99
    loan_intent                                      -10.07
    loan_amnt                                         +3.15
    person_emp_length                                 -1.69
                                                     ------
    Feature Points totali                             +2.82

    TOTAL SCORE                                      527.77

Il contributo positivo maggiore deriva da person_income (+10.73 punti):
il reddito di 62,000 ricade infatti in una fascia associata a un rischio
inferiore rispetto alla popolazione di riferimento.

Anche l'assenza di precedenti default (+6.99 punti) e un
loan_percent_income pari a 0.16 (+6.89 punti) contribuiscono positivamente
allo score.
Al contrario, la condizione RENT (-13.18 punti) e la finalità MEDICAL
(-10.07 punti) sono associate, nei dati di sviluppo, a livelli di rischio
relativamente superiori e determinano quindi penalizzazioni dello score.

loan_amnt fornisce un contributo moderatamente positivo (+3.15 punti),
mentre person_emp_length presenta un impatto negativo ma molto contenuto
(-1.69 punti).

La somma dei contributi specifici delle feature è pari a +2.82 punti.
Aggiungendola ai Base Points:

    524.96 + 2.82 = 527.77

si ricostruisce lo score complessivo del cliente.

Lo score pari a 527.77 corrisponde a una PD stimata del 19.6427%.
Il controllo indipendente dello score calcolato tramite PD e dello score
ottenuto sommando Base Points e Feature Points restituisce differenza
nulla, confermando la coerenza matematica della decomposizione.

IMPORTANTE
I contributi in punti devono essere interpretati come componenti della
predizione del modello e non come effetti causali.
Ad esempio, il contributo negativo associato alla categoria RENT non
significa che vivere in affitto causi un aumento del rischio di default.
Significa esclusivamente che, nel campione utilizzato per sviluppare il
modello e tenendo conto della specificazione adottata, tale categoria
contribuisce alla predizione attraverso il WoE e il coefficiente stimato.
La decomposizione rende quindi la decisione del modello trasparente e
ricostruibile a livello di singola osservazione.
"""
# =============================================================================
# MASTER SCORECARD TABLE
# =============================================================================
# Obiettivo:
# costruire la tabella completa della scorecard riportando, per ogni feature
# e per ogni bin:
#
#Feature -> Bin -> Count -> Event Rate -> WoE -> Beta -> Points
#
#La formula utilizzata per i punti è:
#
#Points_j = -FACTOR * Beta_j * WoE_j
#
# I Base Points (524.96) vengono aggiunti una sola volta allo score complessivo
# del cliente e NON ai singoli bin.
# =============================================================================

master_scorecard_rows = []

# CICLO SU TUTTE LE FEATURE DEL MODELLO
for feature in X_train_woe.columns:

    # Oggetto OptimalBinning già fittato sul training set
    binning_object = BINNING_OBJECTS_FINAL[feature]

    # Tabella di binning costruita sul training set
    binning_table = binning_object.binning_table.build()

    # Coefficiente Logit associato alla feature
    beta = float(BETA_DICT[feature])

    # ESTRAZIONE DEI BIN
    
    for _, row in binning_table.iterrows():

        bin_name = row["Bin"]

        # Escludiamo:
        # - riga Totals
        # - Special vuoto
        # - Missing vuoto
        #
        # Manteniamo invece Special/Missing se in futuro avessero osservazioni.

        if str(bin_name).strip() == "":
            continue

        count = row["Count"]

        # Escludiamo i bin senza osservazioni
        if pd.isna(count) or count == 0:
            continue

        woe = float(row["WoE"])
        event_rate = float(row["Event rate"])
        count_pct = float(row["Count (%)"])

        # CALCOLO DEI PUNTI
       
        points = -FACTOR * beta * woe

        master_scorecard_rows.append({
            "feature": feature,
            "bin": str(bin_name),
            "count": int(count),
            "count_pct": count_pct,
            "event_rate": event_rate,
            "woe": woe,
            "beta": beta,
            "points": points})

# CREAZIONE DATAFRAME FINALE
master_scorecard = pd.DataFrame(master_scorecard_rows)

# FORMATTAZIONE E ORDINAMENTO MASTER SCORECARD

# Conversione in percentuale numerica
master_scorecard["count_pct"] = (
    master_scorecard["count_pct"] * 100)

master_scorecard["event_rate"] = (
    master_scorecard["event_rate"] * 100)

# Ordine delle feature utilizzato dal modello
feature_order = list(X_train_woe.columns)

NUMERIC_FEATURES_SCORECARD = [
    "loan_percent_income",
    "person_income",
    "loan_amnt",
    "person_emp_length"]

CATEGORICAL_FEATURES_SCORECARD = [
    "person_home_ownership",
    "cb_person_default_on_file",
    "loan_intent"]

# Creiamo una versione ordinata per la visualizzazione
# - Numeriche: mantengono l'ordine originale prodotto da OptimalBinning
# - Categoriche: ordinate per Event Rate crescente

master_scorecard_ordered = []

for feature in feature_order:

    tmp = master_scorecard[
        master_scorecard["feature"] == feature
    ].copy()

    if feature in CATEGORICAL_FEATURES_SCORECARD:

        # Categorie dalla meno rischiosa alla più rischiosa
        tmp = tmp.sort_values(
            by="event_rate",
            ascending=True)

    # Per le numeriche NON applichiamo nessun sort:
    # conserviamo l'ordine con cui i bin sono stati inseriti
    # nella Master Scorecard da OptimalBinning.

    master_scorecard_ordered.append(tmp)

master_scorecard_display = pd.concat(
    master_scorecard_ordered,
    ignore_index=True)

# OUTPUT
print("\n=== MASTER SCORECARD TABLE ===")
print(
    master_scorecard_display.to_string(
        index=False,
        formatters={
            "count_pct": "{:.2f}%".format,
            "event_rate": "{:.2f}%".format,
            "woe": "{:.6f}".format,
            "beta": "{:.6f}".format,
            "points": "{:+.2f}".format}))
# === MASTER SCORECARD TABLE ===
#                   feature                   bin  count count_pct   event_rate   woe      beta     points
#       loan_percent_income          (-inf, 0.05)   2367    10.43%      9.76%   0.951162 -0.840135 +23.06
#       loan_percent_income          [0.05, 0.07)   1861     8.20%     11.23%   0.794297 -0.840135 +19.25
#       loan_percent_income          [0.07, 0.13)   5945    26.21%     12.82%   0.644082 -0.840135 +15.61
#       loan_percent_income          [0.13, 0.16)   1774     7.82%     14.26%   0.520623 -0.840135 +12.62
#       loan_percent_income          [0.16, 0.18)   1632     7.19%     17.40%   0.284292 -0.840135  +6.89
#       loan_percent_income          [0.18, 0.20)   2095     9.23%     18.57%   0.205217 -0.840135  +4.97
#       loan_percent_income          [0.20, 0.25)   2637    11.62%     19.49%   0.145251 -0.840135  +3.52
#       loan_percent_income          [0.25, 0.31)   1722     7.59%     26.25%  -0.240021 -0.840135  -5.82
#       loan_percent_income          [0.31, 0.38)   1459     6.43%     68.81%  -2.064561 -0.840135 -50.05
#       loan_percent_income           [0.38, inf)   1194     5.26%     72.36%  -2.235591 -0.840135 -54.19

#             person_income      (-inf, 23002.00)   1159     5.11%     63.33%  -1.819531 -0.808048 -42.42
#             person_income  [23002.00, 34999.50)   3121    13.76%     39.22%  -0.834961 -0.808048 -19.47
#             person_income  [34999.50, 39937.50)   1628     7.18%     27.09%  -0.282971 -0.808048  -6.60
#             person_income  [39937.50, 49977.50)   3367    14.84%     21.53%   0.020009 -0.808048  +0.47
#             person_income  [49977.50, 59736.00)   3014    13.29%     20.54%   0.079922 -0.808048  +1.86
#             person_income  [59736.00, 79993.50)   4775    21.05%     15.02%   0.460259 -0.808048 +10.73
#             person_income [79993.50, 118037.50)   3697    16.30%      9.36%   0.997465 -0.808048 +23.26
#             person_income      [118037.50, inf)   1925     8.49%      8.10%   1.155203 -0.808048 +26.93

#     person_home_ownership               ['OWN']   1784     7.86%      7.68%   1.213619 -0.900741 +31.54
#     person_home_ownership          ['MORTGAGE']   9401    41.44%     12.50%   0.672921 -0.900741 +17.49
#     person_home_ownership      ['RENT' 'OTHER']  11501    50.70%     31.74% - 0.507197 -0.900741 -13.18

# cb_person_default_on_file                 ['N']  18644    82.18%     18.50%   0.209416 -1.156857  +6.99
# cb_person_default_on_file                 ['Y']   4042    17.82%     37.41%  -0.758325 -1.156857 -25.31

#               loan_intent           ['VENTURE']   3977    17.53%     15.16%   0.448826 -1.300208 +16.84
#               loan_intent         ['EDUCATION']   4540    20.01%     17.27%   0.293590 -1.300208 +11.01
#               loan_intent          ['PERSONAL']   3849    16.97%     19.67%   0.134099 -1.300208  +5.03
#               loan_intent   ['HOMEIMPROVEMENT']   2514    11.08%     26.57%  -0.256623 -1.300208  -9.63
#               loan_intent           ['MEDICAL']   4186    18.45%     26.80%  -0.268502 -1.300208 -10.07
#               loan_intent ['DEBTCONSOLIDATION']   3620    15.96%     28.40%  -0.348296 -1.300208 -13.07

#                 loan_amnt       (-inf, 3475.00)   2981    13.14%     21.74%   0.007909 -0.916249  +0.21
#                 loan_amnt    [3475.00, 4762.50)   1851     8.16%     20.53%   0.080416 -0.916249  +2.13
#                 loan_amnt    [4762.50, 5087.50)   1755     7.74%     18.75%   0.193460 -0.916249  +5.11
#                 loan_amnt    [5087.50, 6262.50)   1968     8.67%     16.21%   0.369622 -0.916249  +9.77
#                 loan_amnt    [6262.50, 7375.00)   1506     6.64%     14.74%   0.481947 -0.916249 +12.74
#                 loan_amnt    [7375.00, 8262.50)   1613     7.11%     18.10%   0.236280 -0.916249  +6.25
#                 loan_amnt   [8262.50, 10587.50)   3421    15.08%     19.91%   0.119040 -0.916249  +3.15
#                 loan_amnt  [10587.50, 12837.50)   2138     9.42%     20.81%   0.063072 -0.916249  +1.67
#                 loan_amnt  [12837.50, 18087.50)   3090    13.62%     27.15%  -0.286192 -0.916249  -7.57
#                 loan_amnt  [18087.50, 22225.00)   1141     5.03%     32.60%  -0.546914 -0.916249 -14.46
#                 loan_amnt       [22225.00, inf)   1222     5.39%     35.60%  -0.680229 -0.916249 -17.98

#         person_emp_length          (-inf, 0.50)   2813    12.40%     28.19%  -0.338081 -0.173177  -1.69
#         person_emp_length          [0.50, 1.50)   2035     8.97%     26.98%  -0.277366 -0.173177  -1.39
#         person_emp_length          [1.50, 2.50)   2656    11.71%     25.38%  -0.194479 -0.173177  -0.97
#         person_emp_length          [2.50, 4.50)   5046    22.24%     22.37%  -0.029117 -0.173177  -0.15
#         person_emp_length          [4.50, 7.50)   5422    23.90%     18.74%   0.193983 -0.173177  +0.97
#         person_emp_length          [7.50, 9.50)   2170     9.57%     17.97%   0.245111 -0.173177  +1.22
#         person_emp_length           [9.50, inf)   2544    11.21%     16.16%   0.373581 -0.173177  +1.87


# SCORECARD GENERAL INFORMATION
print("\n=== SCORECARD GENERAL INFORMATION ===")
print(f"Base Score:       {BASE_SCORE}")
print(f"Base Odds:        {BASE_ODDS}:1")
print(f"Base PD:          {BASE_PD:.4%}")
print(f"PDO:              {PDO}")
print(f"Factor:           {FACTOR:.4f}")
print(f"Offset:           {OFFSET:.4f}")
print(f"Logit Intercept:  {INTERCEPT:.6f}")
print(f"Base Points:      {BASE_POINTS:.2f}")
# === SCORECARD GENERAL INFORMATION ===
# Base Score:       600
# Base Odds:        50:1
# Base PD:          1.9608%
# PDO:              20
# Factor:           28.8539
# Offset:           487.1229
# Logit Intercept:  -1.311198
# Base Points:      524.96

# MASTER SCORECARD SANITY CHECK
print("\n=== POINTS RANGE BY FEATURE ===")
points_range = (
    master_scorecard
    .groupby("feature", observed=True)["points"]
    .agg(
        min_points="min",
        max_points="max" ))

points_range["range_points"] = (
    points_range["max_points"]
    - points_range["min_points"])

points_range = (
    points_range
    .sort_values("range_points", ascending=False))

print(
    points_range.to_string(
        formatters={
            "min_points": "{:+.2f}".format,
            "max_points": "{:+.2f}".format,
            "range_points": "{:.2f}".format}))
# === POINTS RANGE BY FEATURE ===
#                           min_points max_points range_points
# feature                                                     
# loan_percent_income           -54.19     +23.06        77.25
# person_income                 -42.42     +26.93        69.36
# person_home_ownership         -13.18     +31.54        44.72
# cb_person_default_on_file     -25.31      +6.99        32.30
# loan_amnt                     -17.98     +12.74        30.72
# loan_intent                   -13.07     +16.84        29.90
# person_emp_length              -1.69      +1.87         3.56
"""
MASTER SCORECARD - INTERPRETAZIONE FINALE

La Master Scorecard rappresenta la traduzione completa della regressione
logistica WoE in un sistema additivo di punti.
Per ogni variabile e per ciascun bin vengono riportati:

    - numerosità e quota della popolazione;
    - Default Rate osservato;
    - Weight of Evidence (WoE);
    - coefficiente Beta della regressione logistica;
    - contributo in punti allo score.

Il contributo di ciascun bin è determinato dalla relazione:
Feature Points = -Factor * Beta * WoE
mentre lo score complessivo del cliente è:
Total Score = Base Points + somma dei Feature Points
con Base Points pari a 524.96.
L'analisi evidenzia una struttura del rischio complessivamente coerente
e interpretabile.

LOAN_PERCENT_INCOME
Presenta il maggiore range di punti nella scorecard
e rappresenta quindi la variabile con la maggiore capacità potenziale
di modificare lo score tra i propri bin osservati. Il Default Rate cresce 
dal 9.76% per valori inferiori al 5% fino al 72.36% per valori pari o superiori
al 38%.
Parallelamente, il contributo allo score passa da +23.06 a -54.19 punti.
La variabile presenta un range complessivo di 77.25 punti, il maggiore
dell'intera scorecard, mostrando come l'incidenza del finanziamento sul
reddito rappresenti uno dei principali elementi di segmentazione del
rischio nel modello.

PERSON_INCOME
Presenta una relazione fortemente ordinata con il rischio. Il Default Rate
passa dal 63.33% nella fascia di reddito più bassa all'8.10% nella fascia
superiore a 118,037.50.
Il contributo allo score varia conseguentemente da -42.42 a +26.93 punti,
per un range complessivo di 69.36 punti.

PERSON_HOME_OWNERSHIP
La categoria OWN presenta il Default Rate più contenuto (7.68%) e riceve
+31.54 punti. MORTGAGE presenta un profilo intermedio (12.50% e +17.49
punti), mentre RENT/OTHER mostra il rischio più elevato (31.74%) e riceve
una penalizzazione di -13.18 punti.
Il range complessivo è pari a 44.72 punti.

CB_PERSON_DEFAULT_ON_FILE
L'assenza di precedenti default è associata a un Default Rate del 18.50%
e a +6.99 punti, mentre la presenza di un precedente default presenta un
Default Rate del 37.41% e determina -25.31 punti.
Il range complessivo è pari a 32.30 punti.

LOAN_INTENT
Le diverse finalità del finanziamento mostrano livelli di rischio
eterogenei.

VENTURE presenta il Default Rate più basso (15.16%) e riceve +16.84 punti,
seguito da EDUCATION e PERSONAL.

HOMEIMPROVEMENT, MEDICAL e DEBTCONSOLIDATION presentano Default Rate
progressivamente superiori e contributi negativi. DEBTCONSOLIDATION
rappresenta la categoria più penalizzata, con Default Rate del 28.40%
e -13.07 punti.
Il range complessivo della variabile è pari a 29.90 punti.

LOAN_AMNT
La relazione tra importo del prestito e rischio non è perfettamente
monotona lungo tutta la distribuzione.
Per gli importi più contenuti il Default Rate inizialmente diminuisce,
raggiungendo il minimo del 14.74% nella fascia 6,262.50-7,375.00,
per poi aumentare progressivamente per importi superiori.
Per finanziamenti superiori a 22,225 il Default Rate raggiunge il 35.60%
e il contributo scende a -17.98 punti.
Questo comportamento suggerisce una relazione non lineare tra importo
richiesto e rischio, che il binning WoE consente di rappresentare senza
imporre una relazione lineare sulla variabile originale.
Il range complessivo è pari a 30.72 punti.

PERSON_EMP_LENGTH
La durata dell'occupazione presenta una relazione ordinata ma molto più
debole rispetto agli altri driver.
Il Default Rate diminuisce dal 28.19% per anzianità inferiore a 0.5 anni
al 16.16% per anzianità superiore a 9.5 anni.
Tuttavia, il contributo varia soltanto da -1.69 a +1.87 punti, per un range
complessivo di appena 3.56 punti.
La variabile fornisce quindi informazione incrementale al modello, ma il
suo impatto individuale sulla scorecard rimane contenuto.

IMPORTANZA DELLE VARIABILI
Il range dei punti consente di osservare la capacità potenziale di ciascuna
feature di modificare lo score:

    loan_percent_income          77.25
    person_income                69.36
    person_home_ownership        44.72
    cb_person_default_on_file    32.30
    loan_amnt                    30.72
    loan_intent                  29.90
    person_emp_length             3.56

loan_percent_income e person_income risultano quindi i principali driver
della scorecard.
È importante sottolineare che questa misura rappresenta l'ampiezza
potenziale dei contributi in punti tra i bin estremi e non deve essere
interpretata come una misura causale o come una feature importance globale
ponderata per la frequenza della popolazione.
Nel modello WoE l'impatto effettivo di una variabile dipende infatti
congiuntamente dal coefficiente logistico, dai WoE dei relativi bin e dalla
distribuzione dei clienti tra tali bin.

CONCLUSIONE
Nel complesso, la Master Scorecard presenta una struttura economicamente
interpretabile e coerente con i pattern empirici osservati nel development
sample.
Maggiore capacità reddituale, minore incidenza del finanziamento sul
reddito, assenza di precedenti default e alcune condizioni abitative o
finalità del prestito associate empiricamente a minore rischio producono
score più elevati.
Viceversa, configurazioni associate nel campione a Default Rate superiori
determinano penalizzazioni dello score.
La scorecard permette quindi di passare dalla PD prodotta dalla regressione
logistica a una rappresentazione completamente decomponibile e verificabile
del rischio di ciascun cliente, preservando il ranking e la struttura
predittiva del modello originario.
"""
# =============================================================================
# RISK CLASSES / RATING GRADES
#Dopo aver costruito i decili di rischio, vogliamo costruire una classificazione
#degli scores. Attenzione! Non possiamo semplicemente inventare soglie del tipo 
#"A se score > 600" perché non abbiamo policy creditizie della banca. Quindi,
#applicchiamo un approccio data-driven basato sulla distribuzione OOF 
#del training set. Sono state scelte 6 classi:
#| Grade | PD predetta | Interpretazione   |
#| ----- | ----------: | ----------------- |
#| **A** |        < 3% | Very Low Risk     |
#| **B** |    3% – <5% | Low Risk          |
#| **C** |   5% – <10% | Moderate-Low Risk |
#| **D** |  10% – <20% | Moderate Risk     |
#| **E** |  20% – <40% | High Risk         |
#| **F** |       ≥ 40% | Very High Risk    |

#Ma attenzione: questi nomi sono descrittivi, non equivalgono a rating bancari 
#ufficiali.
# STEP 1 - ANALISI DELLA DISTRIBUZIONE OOF SCORE
# Conversione delle PD OOF in Credit Score
# Formula:
# Score = OFFSET + FACTOR * ln((1 - PD) / PD)
# Utilizziamo le probabilità OOF perché ogni osservazione del training set
# è stata valutata da un modello che non l'ha utilizzata durante il fit.

oof_pd_safe = np.clip(
    oof_pred_proba,
    1e-8,
    1 - 1e-8)

oof_scores = (
    OFFSET
    + FACTOR * np.log(
        (1 - oof_pd_safe) / oof_pd_safe))

oof_scores = pd.Series(
    oof_scores,
    index=y_train.index,
    name="score")


# Dataset di analisi
rating_dev = pd.DataFrame({
    "score": oof_scores,
    "predicted_pd": oof_pred_proba,
    "default": y_train})

# Distribuzione dello score
print("=== OOF SCORE DISTRIBUTION ===")
print(
    rating_dev["score"]
    .describe(
        percentiles=[
            0.01,
            0.05,
            0.10,
            0.20,
            0.30,
            0.40,
            0.50,
            0.60,
            0.70,
            0.80,
            0.90,
            0.95,
            0.99]).round(2))
# === OOF SCORE DISTRIBUTION ===
# count    22686.00
# mean       538.19
# std         44.72
# min        380.50
# 1%         419.06
# 5%         451.47
# 10%        472.96
# 20%        502.12
# 30%        519.62
# 40%        532.51
# 50%        543.97
# 60%        554.32
# 70%        565.13
# 80%        577.00
# 90%        591.45
# 95%        601.89
# 99%        617.17
# max        648.26


# Distribuzione per ventili
# Utilizziamo 20 gruppi solamente come strumento diagnostico.
# NON rappresentano ancora le rating classes definitive.
#quindi i 22.686 clienti del training set li dividiamo per 20, ottendendo
#per ogni ventile circa 1134 osservazioni ossia il 5% della popolazione.
rating_dev["score_ventile"] = pd.qcut(
    rating_dev["score"],
    q=20,
    duplicates="drop")

score_profile = (
    rating_dev
    .groupby(
        "score_ventile",
        observed=True
    )
    .agg(
        observations=("default", "size"),
        defaults=("default", "sum"),
        min_score=("score", "min"),
        max_score=("score", "max"),
        mean_score=("score", "mean"),
        mean_predicted_pd=("predicted_pd", "mean"),
        observed_default_rate=("default", "mean")).reset_index())

# Ordiniamo dal punteggio più alto
# (profilo più sicuro)
# al punteggio più basso
# (profilo più rischioso)

score_profile = score_profile.sort_values(
    "mean_score",
    ascending=False).reset_index(drop=True)

# Formattazione output
score_profile_display = score_profile.copy()

score_profile_display["min_score"] = (
    score_profile_display["min_score"]
    .map("{:.2f}".format))

score_profile_display["max_score"] = (
    score_profile_display["max_score"]
    .map("{:.2f}".format))

score_profile_display["mean_score"] = (
    score_profile_display["mean_score"]
    .map("{:.2f}".format))

score_profile_display["mean_predicted_pd"] = (
    score_profile_display["mean_predicted_pd"]
    .map("{:.2%}".format))

score_profile_display["observed_default_rate"] = (
    score_profile_display["observed_default_rate"]
    .map("{:.2%}".format))


print("\n=== OOF SCORE RISK PROFILE - VENTILES ===")
print(
    score_profile_display[
        [
            "observations",
            "defaults",
            "min_score",
            "max_score",
            "mean_score",
            "mean_predicted_pd",
            "observed_default_rate"
        ]
    ].to_string(index=False))
# ┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
# │ === OOF SCORE RISK PROFILE - VENTILES ===                                                              │
# ├──────┬──────────────┬──────────┬───────────┬───────────┬────────────┬─────────────────┬────────────────┤
# │ Vent │ Observations │ Defaults │ Min Score │ Max Score │ Mean Score │ Mean Pred. PD   │ Obs. Def. Rate │
# ├──────┼──────────────┼──────────┼───────────┼───────────┼────────────┼─────────────────┼────────────────┤
# │ 1    │         1134 │       16 │    601.89 │    648.26 │     611.49 │           1.37% │          1.41% │
# │ 2    │         1134 │       31 │    591.45 │    601.89 │     596.27 │           2.24% │          2.73% │
# │ 3    │         1135 │       53 │    583.64 │    591.45 │     587.59 │           2.99% │          4.67% │
# │ 4    │         1134 │       67 │    577.00 │    583.60 │     580.26 │           3.82% │          5.91% │
# │ 5    │         1135 │       66 │    570.86 │    577.00 │     573.89 │           4.72% │          5.81% │
# │ 6    │         1134 │       98 │    565.13 │    570.86 │     568.01 │           5.72% │          8.64% │
# │ 7    │         1134 │       106│    559.54 │    565.13 │     562.40 │           6.87% │          9.35% │
# │ 8    │         1133 │       124│    554.34 │    559.54 │     556.99 │           8.16% │         10.94% │
# │ 9    │         1136 │       127│    549.15 │    554.32 │     551.71 │           9.65% │         11.18% │
# │ 10   │         1134 │       143│    543.97 │    549.15 │     546.52 │          11.33% │         12.61% │
# │ 11   │         1134 │       162│    538.16 │    543.96 │     541.14 │          13.34% │         14.29% │
# │ 12   │         1134 │       173│    532.55 │    538.16 │     535.30 │          15.86% │         15.26% │
# │ 13   │         1135 │       184│    527.11 │    532.51 │     529.93 │          18.50% │         16.21% │
# │ 14   │         1134 │       221│    519.63 │    527.10 │     523.57 │          22.07% │         19.49% │
# │ 15   │         1134 │       236│    511.93 │    519.61 │     515.97 │          26.92% │         20.81% │
# │ 16   │         1134 │       300│    502.12 │    511.91 │     506.71 │          33.69% │         26.46% │
# │ 17   │         1135 │       366│    491.34 │    502.12 │     497.29 │          41.31% │         32.25% │
# │ 18   │         1134 │       555│    472.97 │    491.34 │     482.42 │          54.03% │         48.94% │
# │ 19   │         1134 │       851│    451.57 │    472.96 │     463.91 │          68.90% │         75.04% │
# │ 20   │         1135 │      1083│    380.50 │    451.43 │     432.48 │          85.88% │         95.42% │
# └──────┴──────────────┴──────────┴───────────┴───────────┴────────────┴─────────────────┴────────────────┘
#i 1134 clienti che appetengono al primo ventile, hanno uno scores che va da 601.89
#○a 648.26, con uno scores medio del 611.50 e registrano una probabilità di default
#dell'1.41%.
"""
INTERPRETAZIONE OOF SCORE RISK PROFILE

L'analisi per ventili evidenzia una chiara capacità dello score di ordinare
la popolazione per livello di rischio. Al diminuire del credit score aumenta
progressivamente il Default Rate osservato: il ventile con score più elevati
(601.89-648.26) presenta un Default Rate dell'1.41%, mentre quello con gli
score più bassi (380.50-451.43) raggiunge il 95.42%.
La relazione risulta sostanzialmente monotona lungo l'intera distribuzione,
con una sola lieve inversione tra due ventili adiacenti (5.91% vs 5.81%),
riconducibile alla normale variabilità campionaria.
L'analisi conferma quindi che la trasformazione della PD in credit score
preserva correttamente l'ordinamento del rischio:
        SCORE ALTO  -> RISCHIO BASSO
        SCORE BASSO -> RISCHIO ALTO
Il confronto tra PD media predetta e Default Rate osservato conferma inoltre
quanto già emerso dall'analisi di calibrazione: il ranking del rischio è
forte, mentre permangono alcune differenze locali tra rischio previsto e
rischio effettivamente osservato.
"""

#Ai fini del progetto, vengono definite sei classi illustrative di rischio sulla 
#base della PD stimata. Le soglie non rappresentano rating regolamentari né cut-off 
#di concessione del credito, ma costituiscono una segmentazione del rischio 
#finalizzata all'interpretazione e alla rappresentazione della scorecard.

# =============================================================================
# RISK CLASSES - CANDIDATE PD BANDS ON OOF TRAINING SET
# =============================================================================
# Obiettivo:
# testare una segmentazione illustrativa della PD in 6 classi di rischio.
# Le soglie vengono valutate esclusivamente sulle probabilità OOF del
# training set, senza utilizzare il test set.
#
# Candidate PD bands:
# A : PD < 3%
# B : 3% <= PD < 5%
# C : 5% <= PD < 10%
# D : 10% <= PD < 20%
# E : 20% <= PD < 40%
# F : PD >= 40%
#
# Le classi sono illustrative e NON rappresentano rating regolamentari
# o cut-off di concessione del credito.

#DEFINIZIONE DELLE SOGLIE PD
PD_CUTOFFS = [
    -np.inf,
    0.03,
    0.05,
    0.10,
    0.20,
    0.40,
    np.inf]

RISK_GRADES = [
    "A",
    "B",
    "C",
    "D",
    "E",
    "F"]

#ASSEGNAZIONE DELLE CLASSI ALLE PD OOF
rating_dev["risk_grade"] = pd.cut(
    rating_dev["predicted_pd"],
    bins=PD_CUTOFFS,
    labels=RISK_GRADES,
    right=False,
    ordered=True)

# 3. PROFILO DI RISCHIO PER CLASSE
risk_grade_profile = (
    rating_dev
    .groupby(
        "risk_grade",
        observed=True
    )
    .agg(
        observations=("default", "size"),
        defaults=("default", "sum"),
        min_pd=("predicted_pd", "min"),
        max_pd=("predicted_pd", "max"),
        mean_predicted_pd=("predicted_pd", "mean"),
        observed_default_rate=("default", "mean"),
        min_score=("score", "min"),
        max_score=("score", "max"),
        mean_score=("score", "mean")).reset_index())

# 4. POPULATION SHARE
risk_grade_profile["population_pct"] = (
    risk_grade_profile["observations"]
    / len(rating_dev))

# 5. CALIBRATION GAP PER CLASSE
risk_grade_profile["calibration_gap"] = (
    risk_grade_profile["observed_default_rate"]
    - risk_grade_profile["mean_predicted_pd"])

# 6. FORMATTAZIONE PER VISUALIZZAZIONE
risk_grade_display = risk_grade_profile.copy()

for col in [
    "min_pd",
    "max_pd",
    "mean_predicted_pd",
    "observed_default_rate",
    "population_pct",
    "calibration_gap"
]:
    risk_grade_display[col] = (
        risk_grade_display[col]
        .map("{:.2%}".format)
    )

for col in [
    "min_score",
    "max_score",
    "mean_score"
]:
    risk_grade_display[col] = (
        risk_grade_display[col]
        .map("{:.2f}".format))

print("\n=== OOF RISK GRADE PROFILE - CANDIDATE BANDS ===")
print(
    risk_grade_display[
        [
            "risk_grade",
            "observations",
            "population_pct",
            "defaults",
            "min_pd",
            "max_pd",
            "mean_predicted_pd",
            "observed_default_rate",
            "calibration_gap",
            "min_score",
            "max_score",
            "mean_score"
        ]
    ].to_string(index=False))
# ┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
# │ === OOF RISK GRADE PROFILE - CANDIDATE BANDS ===                                                                                                                │
# ├───────┬──────────────┬──────────┬──────────┬────────┬────────┬─────────────┬─────────────┬───────────┬───────────┬───────────┬────────────┐
# │ Grade │ Observations │ Pop. Pct │ Defaults │ Min PD │ Max PD │ Mean PredPD │ Obs.Def Rate│ Calib.Gap │ Min Score │ Max Score │ Mean Score │
# ├───────┼──────────────┼──────────┼──────────┼────────┼────────┼─────────────┼─────────────┼───────────┼───────────┼───────────┼────────────┤
# │ A     │         2870 │   12.65% │       75 │  0.37% │  3.00% │       2.01% │       2.61% │     0.60% │    587.43 │    648.26 │     600.84 │
# │ B     │         2560 │   11.28% │      141 │  3.00% │  5.00% │       3.97% │       5.51% │     1.54% │    572.10 │    587.42 │     579.37 │
# │ C     │         4468 │   19.69% │      435 │  5.00% │ 10.00% │       7.28% │       9.74% │     2.45% │    550.53 │    572.07 │     561.10 │
# │ D     │         4844 │   21.35% │      699 │ 10.00% │ 20.00% │      14.46% │      14.43% │    -0.03% │    527.12 │    550.51 │     538.97 │
# │ E     │         3842 │   16.94% │      890 │ 20.00% │ 40.00% │      28.80% │      23.17% │    -5.64% │    498.83 │    527.12 │     513.74 │
# │ F     │         4102 │   18.08% │     2722 │ 40.01% │ 97.58% │      65.07% │      66.36% │     1.29% │    380.50 │    498.81 │     465.68 │
# └───────┴──────────────┴──────────┴──────────┴────────┴────────┴─────────────┴─────────────┴───────────┴───────────┴───────────┴────────────┘


# 7. CHECK MONOTONICITA' DEL DEFAULT RATE
observed_dr = (
    risk_grade_profile["observed_default_rate"]
    .to_numpy())

is_monotonic = np.all(
    np.diff(observed_dr) >= 0)

print("\n=== RISK GRADE MONOTONICITY CHECK ===")
print(
    "Observed Default Rate monotonicamente crescente:",
    is_monotonic)
#=== RISK GRADE MONOTONICITY CHECK ===
#Observed Default Rate monotonicamente crescente: True

# 8. CHECK NUMEROSITA'
print("\n=== MINIMUM CLASS SIZE ===")
smallest_class = (
    risk_grade_profile
    .loc[
        risk_grade_profile["observations"].idxmin()])

print(
    f"Classe meno numerosa: "
    f"{smallest_class['risk_grade']}")

print(
    f"Osservazioni: "
    f"{int(smallest_class['observations'])}")

print(
    f"Quota popolazione: "
    f"{smallest_class['population_pct']:.2%}")
# === MINIMUM CLASS SIZE ===
# Classe meno numerosa: B
# Osservazioni:        2560
# Quota popolazione:   11.28%
"""
INTERPRETAZIONE DELLE RISK CLASSES

La segmentazione proposta produce sei classi di rischio ben differenziate
e con numerosità adeguata. Il Default Rate osservato cresce in modo
strettamente monotono passando dalla classe A alla classe F:

A:  2.61%
B:  5.51%
C:  9.74%
D: 14.43%
E: 23.17%
F: 66.36%

La progressiva riduzione dello score è quindi associata a un deterioramento
coerente del profilo di rischio, confermando la capacità della scorecard di
ordinare correttamente la popolazione.

Le classi presentano inoltre dimensioni comprese tra l'11.28% e il 21.35%
della popolazione, evitando segmenti eccessivamente piccoli. La classe F,
pur rappresentando il 18.08% della popolazione, concentra circa il 54.9%
di tutti i default osservati nel training set.

Le soglie PD del 3%, 5%, 10%, 20% e 40% vengono pertanto mantenute come
segmentazione illustrativa del rischio.
Tali soglie non rappresentano rating regolamentari né cut-off di concessione
del credito. Si tratta di cut-off candidati predefiniti, successivamente
valutati sul Development Sample attraverso le predizioni OOF.
La verifica mostra classi sufficientemente popolate e un Default Rate
strettamente monotono dalla classe A alla classe F.
Sulla base di queste evidenze, le soglie vengono mantenute e congelate
prima della successiva applicazione al Test Set.
Le soglie vengono ora congelate prima della valutazione sul test set.
"""
# =============================================================================
# RISK CLASSES - CONVERSIONE PD CUTOFFS IN SCORE CUTOFFS
# =============================================================================
# Le soglie PD candidate sono state valutate sul Development Sample OOF
# e successivamente congelate:
# A : PD < 3%
# B : 3% <= PD < 5%
# C : 5% <= PD < 10%
# D : 10% <= PD < 20%
# E : 20% <= PD < 40%
# F : PD >= 40%
# Poiché Credit Score e PD sono legati da una trasformazione matematica
# monotona, convertiamo ciascun PD cutoff nel corrispondente Score cutoff.
# Score = OFFSET + FACTOR * ln((1 - PD) / PD)

# 1. FUNZIONE PD -> SCORE
def pd_to_score(pd_value):
    """
    Converte una Probability of Default nel corrispondente Credit Score
    utilizzando i parametri di scaling della scorecard.
    """

    pd_value = np.clip(
        pd_value,
        1e-8,
        1 - 1e-8
    )

    return (
        OFFSET
        + FACTOR * np.log(
            (1 - pd_value) / pd_value))

# 2. CONVERSIONE DEI CUTOFF
pd_thresholds = [0.03, 0.05, 0.10, 0.20, 0.40]

score_thresholds = {
    pd_cutoff: pd_to_score(pd_cutoff)
    for pd_cutoff in pd_thresholds}
print("\n=== PD TO SCORE CUTOFFS ===")
for pd_cutoff, score_cutoff in score_thresholds.items():

    print(
        f"PD = {pd_cutoff:>6.2%}"
        f"  ->  Score = {score_cutoff:.2f}")
# ┌────────────────────────────────────────────────────────┐
# │ === PD TO SCORE MAPPING ===                            │
# ├─────────────────────────────────────┬──────────────────┤
# │ PROBABILITY OF DEFAULT (PD)         │ SCORE CUT-OFF    │
# ├─────────────────────────────────────┼──────────────────┤
# │  3.00%                              │ 587.42           │
# │  5.00%                              │ 572.08           │
# │ 10.00%                              │ 550.52           │
# │ 20.00%                              │ 527.12           │
# │ 40.00%                              │ 498.82           │
# └─────────────────────────────────────┴──────────────────┘


# 3. TABELLA DEFINITIVA DELLE RISK CLASSES
risk_class_definition = pd.DataFrame({

    "risk_grade": [
        "A",
        "B",
        "C",
        "D",
        "E",
        "F"
    ],

    "risk_level": [
        "Very Low Risk",
        "Low Risk",
        "Moderate-Low Risk",
        "Moderate Risk",
        "High Risk",
        "Very High Risk"
    ],

    "pd_range": [
        "PD < 3%",
        "3% <= PD < 5%",
        "5% <= PD < 10%",
        "10% <= PD < 20%",
        "20% <= PD < 40%",
        "PD >= 40%"
    ],

    "score_range": [
        f"Score > {pd_to_score(0.03):.2f}",
        (
            f"{pd_to_score(0.05):.2f} < Score "
            f"<= {pd_to_score(0.03):.2f}"
        ),
        (
            f"{pd_to_score(0.10):.2f} < Score "
            f"<= {pd_to_score(0.05):.2f}"
        ),
        (
            f"{pd_to_score(0.20):.2f} < Score "
            f"<= {pd_to_score(0.10):.2f}"
        ),
        (
            f"{pd_to_score(0.40):.2f} < Score "
            f"<= {pd_to_score(0.20):.2f}"
        ),
        f"Score <= {pd_to_score(0.40):.2f}"
    ]})

print("\n=== FINAL RISK CLASS DEFINITION ===")
print(
    risk_class_definition.to_string(
        index=False))
# ┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
# │ === FINAL RISK CLASS DEFINITION ===                                                                    │
# ├────────────┬───────────────────┬──────────────────┬─────────────────────────────────────────────┤
# │ Risk Grade │ Risk Level        │ PD Range         │ Score Range                                 │
# ├────────────┼───────────────────┼──────────────────┼─────────────────────────────────────────────┤
# │ A          │ Very Low Risk     │ PD < 3%          │ Score > 587.42                              │
# │ B          │ Low Risk          │ 3% <= PD < 5%    │ 572.08 < Score <= 587.42                    │
# │ C          │ Moderate-Low Risk │ 5% <= PD < 10%   │ 550.52 < Score <= 572.08                    │
# │ D          │ Moderate Risk     │ 10% <= PD < 20%  │ 527.12 < Score <= 550.52                    │
# │ E          │ High Risk         │ 20% <= PD < 40%  │ 498.82 < Score <= 527.12                    │
# │ F          │ Very High Risk    │ PD >= 40%        │ Score <= 498.82                             │
# └────────────┴───────────────────┴──────────────────┴─────────────────────────────────────────────┘
"""
FINAL RISK CLASS DEFINITION
Le sei classi di rischio sono costruite a partire da soglie candidate della
Probability of Default precedentemente valutate sul Development Sample
attraverso le predizioni Out-of-Fold.
Dopo averne verificato numerosità e monotonicità del Default Rate, tali soglie
vengono mantenute e convertite nei corrispondenti cut-off di Credit Score
mediante la funzione di scaling della scorecard.

La relazione tra PD e Score è deterministica e monotona: a una PD maggiore
corrisponde sempre uno score inferiore.
Le soglie definitive risultano:
A: PD < 3%        -> Score > 587.42
B: 3%-5%          -> 572.08 < Score <= 587.42
C: 5%-10%         -> 550.52 < Score <= 572.08
D: 10%-20%        -> 527.12 < Score <= 550.52
E: 20%-40%        -> 498.82 < Score <= 527.12
F: PD >= 40%      -> Score <= 498.82
Queste classi hanno finalità illustrative e di segmentazione del rischio e
non rappresentano rating regolamentari né soglie di concessione del credito.
"""
# =============================================================================
# FINAL VALIDATION OF RISK CLASSES ON TEST SET
# =============================================================================
# Le soglie candidate delle Risk Classes sono state valutate esclusivamente
# sul Development Sample OOF e successivamente congelate.
# Il Test Set non viene utilizzato per modificarne i cut-off.
#
# In questa fase vengono applicate al test set senza alcuna modifica.
# Obiettivi:
# 1. verificare la monotonicità del Default Rate;
# 2. verificare la numerosità delle classi;
# 3. confrontare PD media e Default Rate osservato;
# 4. confrontare la struttura delle classi tra OOF Train e Test.

# 1. SCORE DEL TEST SET
test_pd_safe = np.clip(
    y_test_pred_proba,
    1e-8,
    1 - 1e-8)

test_scores = (
    OFFSET
    + FACTOR * np.log(
        (1 - test_pd_safe) / test_pd_safe))

# 2. DATASET DI VALIDAZIONE
rating_test = pd.DataFrame(
    {
        "predicted_pd": y_test_pred_proba,
        "score": test_scores,
        "default": np.asarray(y_test)
    },
    index=y_test.index)

# 3. APPLICAZIONE DELLE SOGLIE CONGELATE
rating_test["risk_grade"] = pd.cut(
    rating_test["predicted_pd"],
    bins=PD_CUTOFFS,
    labels=RISK_GRADES,
    right=False,
    ordered=True)

# 4. PROFILO DELLE RISK CLASSES SUL TEST
test_grade_profile = (
    rating_test
    .groupby(
        "risk_grade",
        observed=True
    )
    .agg(
        observations=("default", "size"),
        defaults=("default", "sum"),
        min_pd=("predicted_pd", "min"),
        max_pd=("predicted_pd", "max"),
        mean_predicted_pd=("predicted_pd", "mean"),
        observed_default_rate=("default", "mean"),
        min_score=("score", "min"),
        max_score=("score", "max"),
        mean_score=("score", "mean")).reset_index())

# Population share
test_grade_profile["population_pct"] = (
    test_grade_profile["observations"]
    / len(rating_test))

# Calibration gap
# positivo  -> sottostima del rischio
# negativo  -> sovrastima del rischio

test_grade_profile["calibration_gap"] = (
    test_grade_profile["observed_default_rate"]
    - test_grade_profile["mean_predicted_pd"])

# 5. OUTPUT TEST SET
test_grade_display = test_grade_profile.copy()

for col in [
    "population_pct",
    "min_pd",
    "max_pd",
    "mean_predicted_pd",
    "observed_default_rate",
    "calibration_gap"
]:
    test_grade_display[col] = (
        test_grade_display[col]
        .map("{:.2%}".format)
    )

for col in [
    "min_score",
    "max_score",
    "mean_score"
]:
    test_grade_display[col] = (
        test_grade_display[col]
        .map("{:.2f}".format))

print("\n=== TEST SET RISK GRADE PROFILE ===")
print(
    test_grade_display[
        [
            "risk_grade",
            "observations",
            "population_pct",
            "defaults",
            "mean_predicted_pd",
            "observed_default_rate",
            "calibration_gap",
            "min_score",
            "max_score",
            "mean_score"]].to_string(index=False))
# ┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
# │ === TEST SET RISK GRADE PROFILE ===                                                                                                    │
# ├───────┬──────────────┬──────────┬──────────┬─────────────┬─────────────┬───────────┬───────────┬───────────┬────────────┤
# │ Grade │ Observations │ Pop. Pct │ Defaults │ Mean PredPD │ Obs.Def Rate│ Calib.Gap │ Min Score │ Max Score │ Mean Score │
# ├───────┼──────────────┼──────────┼──────────┼─────────────┼─────────────┼───────────┼───────────┼───────────┼────────────┤
# │ A     │         1224 │   12.59% │       34 │       2.02% │       2.78% │     0.76% │    587.43 │    644.03 │     600.69 │
# │ B     │         1151 │   11.84% │       72 │       3.97% │       6.26% │     2.28% │    572.16 │    587.42 │     579.34 │
# │ C     │         1905 │   19.59% │      168 │       7.28% │       8.82% │     1.54% │    550.53 │    572.08 │     561.09 │
# │ D     │         1970 │   20.26% │      311 │      14.52% │      15.79% │     1.27% │    527.16 │    550.49 │     538.88 │
# │ E     │         1665 │   17.12% │      363 │      28.73% │      21.80% │    -6.93% │    498.83 │    527.12 │     513.84 │
# │ F     │         1808 │   18.60% │     1178 │      65.43% │      65.15% │    -0.27% │    377.06 │    498.79 │     465.15 │
# └───────┴──────────────┴──────────┴──────────┴─────────────┴─────────────┴───────────┴───────────┴───────────┴────────────┘


# RISK GRADES - OBSERVED DEFAULT RATE ON TEST SET

fig, ax = plt.subplots(figsize=(8, 5))
grades = test_grade_display["risk_grade"].astype(str)
default_rates = (
    test_grade_display["observed_default_rate"]
    .str.rstrip("%")
    .astype(float))
grade_colors = [
    "#8c8c8c",  # A
    "#9a9a9a",  # B
    "#a86f6f",  # C
    "#9b4d4d",  # D
    "#8f2f3f",  # E
    "#800020"   # F
]
bars = ax.bar(
    grades,
    default_rates,
    color=grade_colors)
ax.set_xlabel("Risk Grade", fontweight="bold")
ax.set_ylabel("Observed Default Rate (%)", fontweight="bold")
ax.set_title(
    "Observed Default Rate by Risk Grade - Test Set",
    fontweight="bold")
ax.set_ylim(0, 70)
for label in ax.get_xticklabels():
    label.set_fontweight("bold")
for bar, rate in zip(bars, default_rates):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{rate:.2f}%",
        ha="center",
        va="bottom",
        fontweight="bold")
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(
    "figures/risk_grades_default_rate.png",
    dpi=300,
    bbox_inches="tight")
plt.show()


# 6. MONOTONICITY CHECK SUL TEST
test_dr = (
    test_grade_profile["observed_default_rate"]
    .to_numpy())

test_monotonic = np.all(
    np.diff(test_dr) >= 0)

print("\n=== TEST SET MONOTONICITY CHECK ===")
print(
    "Observed Default Rate monotonicamente crescente:",
    test_monotonic)
#=== TEST SET MONOTONICITY CHECK ===
#Observed Default Rate monotonicamente crescente: True

# 7. CONFRONTO OOF TRAIN vs TEST
train_comparison = (
    risk_grade_profile[
        [
            "risk_grade",
            "population_pct",
            "mean_predicted_pd",
            "observed_default_rate"
        ]
    ]
    .copy()
    .rename(
        columns={
            "population_pct": "train_population_pct",
            "mean_predicted_pd": "train_mean_pd",
            "observed_default_rate": "train_default_rate"}))

test_comparison = (
    test_grade_profile[
        [
            "risk_grade",
            "population_pct",
            "mean_predicted_pd",
            "observed_default_rate"
        ]
    ]
    .copy()
    .rename(
        columns={
            "population_pct": "test_population_pct",
            "mean_predicted_pd": "test_mean_pd",
            "observed_default_rate": "test_default_rate"}))


risk_grade_comparison = pd.merge(
    train_comparison,
    test_comparison,
    on="risk_grade",
    how="outer")


# Differenze Test - Train
risk_grade_comparison["population_shift"] = (
    risk_grade_comparison["test_population_pct"]
    - risk_grade_comparison["train_population_pct"])

risk_grade_comparison["default_rate_shift"] = (
    risk_grade_comparison["test_default_rate"]
    - risk_grade_comparison["train_default_rate"])


# 8. FORMATTAZIONE CONFRONTO
comparison_display = risk_grade_comparison.copy()

percentage_columns = [
    "train_population_pct",
    "test_population_pct",
    "population_shift",
    "train_mean_pd",
    "test_mean_pd",
    "train_default_rate",
    "test_default_rate",
    "default_rate_shift"]

for col in percentage_columns:
    comparison_display[col] = (
        comparison_display[col]
        .map("{:.2%}".format))

print("\n=== RISK GRADES: OOF TRAIN vs TEST ===")
print(
    comparison_display.to_string(
        index=False))
# ┌──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
# │ === RISK GRADES: OOF TRAIN vs TEST ===                                                                                                                                               │
# ├───────┬────────────────┬───────────────┬────────────────────┬───────────────┬──────────────┬───────────────────┬──────────────────┬────────────────────┐
# │ Grade │ Train Pop. Pct │ Train Mean PD │ Train Default Rate │ Test Pop. Pct │ Test Mean PD │ Test Default Rate │ Population Shift │ Default Rate Shift │
# ├───────┼────────────────┼───────────────┼────────────────────┼───────────────┼──────────────┼───────────────────┼──────────────────┼────────────────────┤
# │ A     │         12.65% │         2.01% │              2.61% │        12.59% │        2.02% │             2.78% │           -0.06% │              0.16% │
# │ B     │         11.28% │         3.97% │              5.51% │        11.84% │        3.97% │             6.26% │            0.55% │              0.75% │
# │ C     │         19.69% │         7.28% │              9.74% │        19.59% │        7.28% │             8.82% │           -0.10% │             -0.92% │
# │ D     │         21.35% │        14.46% │             14.43% │        20.26% │       14.52% │            15.79% │           -1.09% │              1.36% │
# │ E     │         16.94% │        28.80% │             23.17% │        17.12% │       28.73% │            21.80% │            0.19% │             -1.36% │
# │ F     │         18.08% │        65.07% │             66.36% │        18.60% │       65.43% │            65.15% │            0.51% │             -1.20% │
# └───────┴────────────────┴───────────────┴────────────────────┴───────────────┴──────────────┴───────────────────┴──────────────────┴────────────────────┘
"""
FINAL VALIDATION OF RISK CLASSES
Le Risk Classes A-F, definite a partire dalle soglie di PD analizzate sul
campione OOF, vengono applicate al Test Set senza modificare i relativi
cut-off. Questa fase consente di verificare se la segmentazione mantiene
anche out-of-sample un ordinamento coerente del rischio.

MONOTONICITA' DEL RISCHIO
Sul Test Set il Default Rate osservato cresce monotonicamente passando
dalla classe A alla classe F:

    A:  2.78%
    B:  6.26%
    C:  8.82%
    D: 15.79%
    E: 21.80%
    F: 65.15%
Il monotonicity check restituisce quindi PASS anche sul campione hold-out.
La segmentazione mantiene pertanto un ordinamento coerente del rischio:
al peggioramento del Risk Grade corrisponde sistematicamente un incremento
del Default Rate osservato.

STABILITA' DELLA DISTRIBUZIONE
La distribuzione della popolazione tra le classi risulta molto simile tra
OOF Train e Test:
              OOF Train       Test
    A           12.65%       12.59%
    B           11.28%       11.84%
    C           19.69%       19.59%
    D           21.35%       20.26%
    E           16.94%       17.12%
    F           18.08%       18.60%

Gli scostamenti risultano contenuti. La maggiore variazione assoluta
riguarda la classe D, la cui quota passa dal 21.35% al 20.26%, con uno
shift di -1.09 punti percentuali.
Anche i Default Rate delle singole classi rimangono complessivamente
coerenti tra OOF Train e Test, senza alterare l'ordinamento delle classi.

CALIBRAZIONE DELLE CLASSI
Il confronto tra PD media prevista e Default Rate osservato mostra tuttavia
che una buona segmentazione del rischio non implica necessariamente una
calibrazione perfetta all'interno di ciascuna classe.
Sul Test Set:
    Grade     Mean PD      Observed DR      Gap
      A        2.02%          2.78%        +0.76%
      B        3.97%          6.26%        +2.28%
      C        7.28%          8.82%        +1.54%
      D       14.52%         15.79%        +1.27%
      E       28.73%         21.80%        -6.93%
      F       65.43%         65.15%        -0.27%

Il Calibration Gap è definito come:
Observed Default Rate - Mean Predicted PD
Un valore positivo indica quindi una sottostima media del rischio, mentre
un valore negativo indica una sovrastima media.
La deviazione più evidente riguarda la classe E, nella quale la PD media
prevista (28.73%) è superiore al Default Rate osservato (21.80%).
Questo risultato è coerente con la miscalibration non lineare già
evidenziata attraverso la Calibration Curve e l'analisi per decili.

INTERPRETAZIONE
Le Risk Classes devono essere interpretate come uno strumento di
segmentazione della popolazione secondo il rischio stimato dal modello
e non come una policy automatica di concessione del credito.
In particolare:
    Grade A non implica automaticamente APPROVE
    Grade F non implica automaticamente REJECT
Una reale credit policy richiederebbe ulteriori informazioni economiche
e gestionali, tra cui LGD, EAD, pricing, marginalità, costi operativi,
capitale assorbito e Risk Appetite dell'istituto.
Analogamente, le soglie di PD pari a 3%, 5%, 10%, 20% e 40% rappresentano
cut-off candidati utilizzati in questo progetto per costruire una
segmentazione interpretabile del rischio. Non costituiscono soglie
regolamentari universali né cut-off economicamente ottimali.

CONCLUSIONE
Nel complesso, la validazione sul Test Set mostra che le Risk Classes
mantengono:

    - Default Rate monotonicamente crescente;
    - distribuzione della popolazione simile al campione OOF;
    - forte separazione tra le classi estreme;
    - capacità di segmentare il portafoglio in fasce di rischio distinte.

Permangono alcune differenze locali di calibrazione, soprattutto nella
classe E, che devono essere considerate separatamente dalla capacità di
ranking.
Le Risk Classes A-F rappresentano quindi un livello sintetico e
interpretabile di aggregazione della PD e del Credit Score, utile per
segmentazione, reporting e monitoring del rischio, senza essere
interpretate come una credit policy operativa definitiva.
"""
# =============================================================================
# FINAL MODEL PERFORMANCE SUMMARY
# =============================================================================
# Obiettivo:
# sintetizzare in un'unica tabella le principali evidenze di performance
# del modello finale.
#
# Aree analizzate:
# 1. Discrimination
# 2. Calibration
# 3. Stability
# 4. Risk Grade Validation

# 1. DISCRIMINATION - TEST SET
FINAL_AUC = roc_auc_score(
    y_test,
    y_test_pred_proba)

FINAL_GINI = 2 * FINAL_AUC - 1


fpr, tpr, _ = roc_curve(
    y_test,
    y_test_pred_proba)

FINAL_KS = np.max(
    tpr - fpr)

# 2. CALIBRATION - TEST SET
FINAL_BRIER = brier_score_loss(
    y_test,
    y_test_pred_proba)

# Baseline:
# previsione costante pari al Default Rate del Training Set
TRAIN_DEFAULT_RATE = y_train.mean()

baseline_predictions = np.full(
    shape=len(y_test),
    fill_value=TRAIN_DEFAULT_RATE)

FINAL_BASELINE_BRIER = brier_score_loss(
    y_test,
    baseline_predictions)

# Calibration Intercept e Slope
pd_safe = np.clip(
    y_test_pred_proba,
    1e-8,
    1 - 1e-8)

logit_predicted_pd = np.log(
    pd_safe / (1 - pd_safe))

X_calibration = sm.add_constant(
    logit_predicted_pd)

calibration_model_final = sm.GLM(
    np.asarray(y_test),
    X_calibration,
    family=sm.families.Binomial()).fit()

FINAL_CALIBRATION_INTERCEPT = (
    calibration_model_final.params[0])

FINAL_CALIBRATION_SLOPE = (
    calibration_model_final.params[1])

# 3. STABILITY
# PSI della distribuzione delle PD / Score
# Già calcolato nella precedente Stability Analysis
FINAL_PD_PSI = psi_total

# PSI massimo tra le feature del modello
FINAL_MAX_FEATURE_PSI = (
    feature_psi_df["PSI"].max())

FINAL_MAX_FEATURE_PSI_NAME = (
    feature_psi_df
    .loc[
        feature_psi_df["PSI"].idxmax(),
        "feature"])

# 4. RISK GRADE VALIDATION
OOF_GRADE_MONOTONIC = np.all(
    np.diff(
        risk_grade_profile[
            "observed_default_rate"
        ].to_numpy()
    ) >= 0)

TEST_GRADE_MONOTONIC = np.all(
    np.diff(
        test_grade_profile[
            "observed_default_rate"
        ].to_numpy()
    ) >= 0)

# 5. FINAL SUMMARY TABLE
final_performance_summary = pd.DataFrame({
    "Area": [
        "Discrimination",
        "Discrimination",
        "Discrimination",

        "Calibration",
        "Calibration",
        "Calibration",
        "Calibration",

        "Stability",
        "Stability",

        "Risk Grades",
        "Risk Grades"
    ],

    "Metric": [
        "ROC-AUC",
        "Gini",
        "KS Statistic",

        "Brier Score",
        "Baseline Brier Score",
        "Calibration Intercept",
        "Calibration Slope",

        "PD / Score PSI",
        "Max Feature PSI",

        "OOF Grade Monotonicity",
        "Test Grade Monotonicity"
    ],

    "Value": [
        FINAL_AUC,
        FINAL_GINI,
        FINAL_KS,

        FINAL_BRIER,
        FINAL_BASELINE_BRIER,
        FINAL_CALIBRATION_INTERCEPT,
        FINAL_CALIBRATION_SLOPE,

        FINAL_PD_PSI,
        FINAL_MAX_FEATURE_PSI,

        OOF_GRADE_MONOTONIC,
        TEST_GRADE_MONOTONIC
    ]})

# 6. OUTPUT
print("\n=== FINAL MODEL PERFORMANCE SUMMARY ===")
for _, row in final_performance_summary.iterrows():

    metric = row["Metric"]
    value = row["Value"]

    if isinstance(value, (bool, np.bool_)):
        value_display = (
            "PASS"
            if value
            else "FAIL"
        )
    else:
        value_display = f"{float(value):.4f}"

    print(
        f"{row['Area']:<16}"
        f" | {metric:<28}"
        f" | {value_display}"
    )
print("\n=== ADDITIONAL STABILITY INFORMATION ===")

print(
    f"Feature con PSI più elevato: "
    f"{FINAL_MAX_FEATURE_PSI_NAME}")

print(
    f"Maximum Feature PSI: "
    f"{FINAL_MAX_FEATURE_PSI:.6f}")

# ┌─────────────────────────────────────────────────────────────────────────────┐
# │ === FINAL MODEL PERFORMANCE SUMMARY ===                                     │
# ├──────────────┬────────────────────────┬───────────┬─────────────────────────┤
# │ Dimensione   │ Metrica                │ Valore    │ Esito / Note            │
# ├──────────────┼────────────────────────┼───────────┼─────────────────────────┤
# │ Discrim.     │ ROC-AUC                │    0.8257 │ Ottima separazione      │
# │ Discrim.     │ Gini                   │    0.6513 │ Elevato potere          │
# │ Discrim.     │ KS Statistic           │    0.4894 │ Forte separazione       │
# │ Calibraz.    │ Brier Score            │    0.1158 │ Migliore della baseline │     │
# │ Calibraz.    │ Baseline Brier Score   │    0.1708 │ Benchmark naive         │
# │ Calibraz.    │ Calibration Intercept  │   -0.0628 │ Prossimo a 0            │
# │ Calibraz.    │ Calibration Slope      │    0.9624 │ Prossimo a 1            │
# │ Stabilità    │ PD Distribution PSI    │    0.0017 │ PASS (< 0.10)           │
# │ Stabilità    │ Max Feature PSI        │    0.0015 │ PASS (< 0.10)           │
# │ Risk Grades  │ OOF Grade Monoton.     │      PASS │ Ranking coerente        │
# │ Risk Grades  │ Test Grade Monoton.    │      PASS │ Ranking coerente        │
# ├──────────────┴────────────────────────┴───────────┴─────────────────────────┤
# │ === ADDITIONAL STABILITY INFORMATION ===                                    │
# ├──────────────────────────────┬──────────────────────────────────────────────┤
# │ Feature con PSI più elevato  │ loan_amnt                                    │
# │ Maximum Feature PSI          │ 0.001479                                     │
# └──────────────────────────────┴──────────────────────────────────────────────┘

"""
FINAL MODEL PERFORMANCE - CONCLUSIONE TECNICA

Il riepilogo finale mostra un modello caratterizzato da una solida capacità
discriminante sul Test Set:

    ROC-AUC      = 0.8257
    Gini         = 0.6513
    KS Statistic = 0.4894

Le tre metriche risultano coerenti tra loro e confermano la capacità del
modello di ordinare i clienti secondo livelli differenti di rischio di
default.
Dal punto di vista probabilistico, il Brier Score del modello è pari a
0.1158, sensibilmente inferiore al Baseline Brier Score di 0.1708 ottenuto
assegnando una probabilità costante pari al Default Rate del Training Set.
Il modello produce quindi probabilità complessivamente più informative
rispetto a una previsione priva di segmentazione individuale del rischio.
La calibrazione globale risulta complessivamente ragionevole:

    Calibration Intercept = -0.0628
    Calibration Slope     =  0.9624

entrambi prossimi ai valori ideali rispettivamente pari a 0 e 1.
Le analisi granulari hanno tuttavia evidenziato alcune differenze locali
tra PD prevista e Default Rate osservato. La calibrazione globale deve
quindi essere interpretata congiuntamente alla Calibration Curve, ai decili
e alle Risk Classes.
Le verifiche di stabilità non evidenziano variazioni materiali tra Training
e Test Set:
PD / Score PSI  = 0.0017
Max Feature PSI = 0.001479
La feature con PSI relativamente più elevato è loan_amnt, ma anche questo
valore rimane estremamente contenuto secondo le soglie orientative adottate.
È importante ricordare che tali risultati rappresentano stabilità
campionaria tra due sottoinsiemi dello stesso dataset e non una verifica
Out-of-Time attraverso differenti periodi economici.
Infine, le Risk Grades mantengono un Default Rate monotonicamente crescente
sia nelle predizioni OOF del Development Sample sia sul Test Set:
OOF Grade Monotonicity  = PASS
Test Grade Monotonicity = PASS

Nel complesso, il modello mostra un buon equilibrio tra:
    - capacità discriminante;
    - qualità delle probabilità stimate;
    - stabilità all'interno del campione disponibile;
    - interpretabilità della struttura WoE / Logit;
    - trasparenza della Credit Scorecard;
    - segmentazione monotona del rischio attraverso le Risk Grades.

Questi risultati supportano l'utilizzo del modello come framework
dimostrativo di sviluppo di una PD Credit Scorecard su dati pubblici,
ferme restando le limitazioni metodologiche e di dataset discusse nelle
sezioni successive.
"""

# Limitations & Regulatory Considerations
"""
Il progetto sviluppa una Probability of Default (PD) scorecard utilizzando
un dataset pubblico e applicando una metodologia orientata
all'interpretabilità, alla robustezza statistica e alla validazione
out-of-sample.

Nonostante i risultati ottenuti, il modello deve essere interpretato come
un progetto dimostrativo di Credit Risk Modelling e non come un modello
regolamentare o production-ready utilizzabile direttamente per decisioni
creditizie reali.

## 1. Public Dataset
Il modello è sviluppato utilizzando un dataset pubblico e non un portafoglio
creditizio originato da una banca.
Di conseguenza, non sono disponibili tutte le informazioni normalmente
necessarie per lo sviluppo di un modello PD in ambito bancario, quali
caratteristiche dettagliate del prodotto, informazioni comportamentali,
performance storica completa del debitore e caratteristiche del processo
di concessione del credito.
I risultati devono pertanto essere interpretati nel contesto specifico
del dataset utilizzato e non possono essere generalizzati direttamente
a un portafoglio creditizio reale.

## 2. Definition of Default
La variabile target `loan_status` viene utilizzata come proxy del default
creditizio.
Il dataset non permette tuttavia di verificare che tale definizione coincida
con una specifica definizione prudenziale di default.
Pertanto, la PD stimata dal modello rappresenta la probabilità dell'evento
identificato da `loan_status` nel dataset e non deve essere interpretata
automaticamente come una PD regolamentare.

## 3. Absence of a Time Dimension
Il dataset non dispone di una struttura temporale sufficientemente completa
per costruire una vera validazione Out-of-Time.
La validazione finale viene quindi effettuata mediante un hold-out Test Set
non utilizzato durante lo sviluppo del modello.
Questo permette di valutare la generalizzazione out-of-sample, ma non consente
di verificare direttamente la stabilità del modello attraverso differenti
periodi economici o cicli creditizi.


##4. PD Interpretation
Le probabilità prodotte dal modello sono PD statistiche stimate rispetto
all'evento osservato nel dataset.
Il dataset non consente inoltre di identificare con sufficiente certezza
uno specifico orizzonte temporale della probabilità stimata. La PD prodotta
dal modello non deve pertanto essere interpretata automaticamente come una
PD a 12 mesi o riferita a un altro orizzonte regolamentare specifico.
Il progetto non effettua una trasformazione esplicita delle probabilità
in stime Point-in-Time (PIT), Through-the-Cycle (TTC) o altre definizioni
di PD utilizzate per specifiche finalità prudenziali o contabili.
La scorecard non deve quindi essere interpretata come un modello IRB,
IFRS 9 o come una stima regolamentare della PD.
La scorecard non deve quindi essere interpretata come un modello IRB,
IFRS 9 o come una stima regolamentare della PD.


## 5. Risk Grades
Le classi di rischio A-F sono state costruite a partire dalle PD stimate
dal modello utilizzando le seguenti soglie:
A: PD < 3%
B: 3% <= PD < 5%
C: 5% <= PD < 10%
D: 10% <= PD < 20%
E: 20% <= PD < 40%
F: PD >= 40%

Le soglie candidate sono state predefinite e successivamente valutate sul
Development Sample attraverso le predizioni Out-of-Fold, verificandone
numerosità e monotonicità del Default Rate.
Sulla base di tali verifiche, i cut-off sono stati mantenuti e congelati
prima della successiva applicazione al Test Set.
Le classi risultano monotone rispetto al Default Rate osservato sia sul
development sample sia sul Test Set.
Tali classi hanno tuttavia finalità esclusivamente illustrative e non
rappresentano rating regolamentari, rating di agenzie esterne o classi
interne approvate da un'istituzione finanziaria.

## 6. Credit Decision Threshold
Il progetto analizza differenti threshold di classificazione e il relativo
trade-off tra Recall, Specificity, False Positive Rate e False Negative Rate.
Non viene tuttavia definita una soglia definitiva di approvazione/rifiuto
del credito.
Una decisione di questo tipo richiederebbe informazioni non disponibili
nel dataset, tra cui costi economici dei falsi positivi e falsi negativi,
Loss Given Default, Exposure at Default, pricing, redditività attesa,
risk appetite e vincoli di politica creditizia.
Per questo motivo le Risk Grades devono essere interpretate come strumento
di segmentazione del rischio e non come una lending policy.

## 7. Calibration
Il modello presenta complessivamente una calibrazione ragionevole, con
Calibration Intercept pari a -0.0628 e Calibration Slope pari a 0.9624.
Le analisi per decili e Risk Grades evidenziano tuttavia alcune deviazioni
locali tra PD predetta e Default Rate osservato.
In particolare, la calibrazione non risulta perfettamente uniforme lungo
l'intera distribuzione del rischio.
In un'applicazione reale sarebbe quindi opportuno monitorare la calibrazione
su nuovi periodi osservativi e valutare eventuali procedure di
recalibration qualora emergessero deviazioni persistenti e materialmente
significative.

## 8. Population Stability

Il confronto tra Development Sample e Test Set evidenzia una forte
somiglianza delle distribuzioni all'interno dello split disponibile.
Il PSI della distribuzione PD/Score pari a circa 0.0017 e PSI delle singole
feature estremamente contenuti.
Questa evidenza deve tuttavia essere interpretata considerando che training
e test provengono dallo stesso dataset originario.
Non rappresenta quindi una verifica della stabilità del modello rispetto
a cambiamenti macroeconomici, variazioni nella credit policy, population
drift o differenti vintage di origination.

## 9. Interpretability and Causality
La struttura WoE / Logistic Regression consente di decomporre la previsione
del modello e di identificare il contributo in punti associato alle singole
caratteristiche del cliente.
Tali contributi devono tuttavia essere interpretati come associazioni
statistiche utilizzate dal modello per la previsione e non come effetti
causali.
Un contributo positivo o negativo allo score associato a una determinata
caratteristica non implica quindi che tale caratteristica causi direttamente
una riduzione o un aumento della probabilità di default.
Il contributo indica esclusivamente che, nel campione e nella specificazione
utilizzati, quella caratteristica partecipa alla previsione attraverso il
relativo WoE e coefficiente logistico.

## 10. Model Governance and Monitoring
Il progetto copre le principali fasi statistiche dello sviluppo e della
validazione di una scorecard, ma non implementa un framework completo di
Model Risk Management.
Un utilizzo reale richiederebbe ulteriori attività quali monitoring
periodico, backtesting su nuovi dati, analisi del deterioramento della
performance, controllo della stabilità delle feature e delle distribuzioni
di score, gestione delle versioni del modello, documentazione formale,
independent validation e processi di governance.


## 11. Fairness and Compliance
Il progetto non costituisce una valutazione completa di fairness,
disparate impact o conformità alle normative applicabili alle decisioni
creditizie.
Prima dell'utilizzo in un processo reale sarebbe necessario verificare
l'assenza di effetti discriminatori indesiderati e la conformità del
modello alle normative e alle policy applicabili.


## Final Consideration

Queste limitazioni non compromettono l'obiettivo del progetto, che consiste
nel dimostrare un processo strutturato di sviluppo di una PD scorecard:
dalla preparazione dei dati e dall'analisi del rischio fino alla costruzione
del modello logistico WoE, alla validazione statistica, alla trasformazione
in Credit Score e alla definizione di classi di rischio interpretabili.
Il modello rappresenta quindi un framework dimostrativo di Credit Risk
Modelling sviluppato su dati pubblici, e non un sistema di rating
regolamentare o una lending policy pronta per l'utilizzo in produzione.
"""
#------------------------------------------------------------------------------
#RECAP
#-----------------------------------------------------------------------------

"""
Executive Summary
Obiettivo del progetto
L'obiettivo del progetto è sviluppare una Credit Scorecard per la stima
della Probability of Default (PD) utilizzando un dataset pubblico relativo
al credito al consumo.
Il progetto segue un approccio tradizionale di Credit Risk Modelling basato
su Optimal Binning, Weight of Evidence (WoE) e Regressione Logistica,
con particolare attenzione all'interpretabilità del modello, alla robustezza
statistica, alla prevenzione del data leakage e alla validazione
out-of-sample.
Il modello finale stima una Probability of Default a livello di singolo
cliente, la converte in un Credit Score interpretabile e successivamente
segmenta la popolazione in sei classi illustrative di rischio (A-F).

## Approccio metodologico
Il processo di sviluppo ha incluso:
- analisi della qualità dei dati ed Exploratory Data Analysis;
- analisi e trattamento dei valori mancanti;
- identificazione ed esclusione di variabili potenzialmente soggette a
  data leakage o circolarità;
- separazione Train/Test;
- Optimal Binning delle variabili numeriche e categoriche;
- trasformazione Weight of Evidence;
- analisi dell'Information Value e selezione delle feature;
- stima della Regressione Logistica;
- analisi della significatività statistica dei coefficienti;
- validazione Out-of-Fold sul development sample;
- analisi della capacità discriminante;
- analisi della calibrazione;
- Threshold Analysis e Confusion Matrix;
- analisi della stabilità della popolazione e delle feature;
- trasformazione della PD in Credit Score;
- costruzione della Master Scorecard;
- explainability dello score a livello di singolo cliente;
- definizione e validazione out-of-sample delle Risk Grades.

## Modello finale
La scorecard finale utilizza sette variabili:
1. loan_percent_income
2. person_income
3. person_home_ownership
4. cb_person_default_on_file
5. loan_intent
6. loan_amnt
7. person_emp_length

Le variabili loan_grade e loan_int_rate sono state deliberatamente
escluse dalla stima del modello.
loan_grade può essere interpretata come il risultato di un precedente
processo di valutazione del rischio, mentre loan_int_rate riflette
potenzialmente un processo di risk-based pricing fortemente collegato
alla valutazione creditizia.
La loro inclusione avrebbe quindi potuto introdurre circolarità e produrre
una sovrastima artificiale della capacità predittiva del modello.

## Performance del modello
Il modello finale mostra una solida capacità discriminante sul Test Set:
┌───────────────────────┬──────────┐
│ Metrica               │ Test Set │
├───────────────────────┼──────────┤
│ ROC-AUC               │ 0.8257   │
│ Gini                  │ 0.6513   │
│ KS Statistic          │ 0.4894   │
│ Brier Score           │ 0.1158   │
│ Baseline Brier Score  │ 0.1708   │
│ Calibration Intercept │-0.0628   │
│ Calibration Slope     │ 0.9624   │
└───────────────────────┴──────────┘


ROC-AUC, Gini e KS evidenziano una buona capacità del modello di ordinare
i clienti in funzione del rischio di default.

Il Brier Score del modello risulta inoltre sensibilmente inferiore
rispetto al benchmark costituito dalla previsione costante basata sul
Default Rate del training set, indicando che le probabilità prodotte dal
modello contengono informazione predittiva rilevante.

Calibration Intercept e Calibration Slope risultano vicini ai valori ideali
rispettivamente pari a 0 e 1.

Le analisi di calibrazione più granulari hanno tuttavia evidenziato alcune
deviazioni locali e non lineari tra PD predetta e Default Rate osservato.


## Principali driver di rischio
L'analisi della Master Scorecard mostra che `loan_percent_income` rappresenta
il principale driver del punteggio, con circa 77 punti di differenza tra
il bin più favorevole e quello meno favorevole.
┌───────────────────────────┬─────────────────┐
│ Feature                   │ Range dei punti │
├───────────────────────────┼─────────────────┤
│ loan_percent_income       │ 77.25           │
│ person_income             │ 69.36           │
│ person_home_ownership     │ 44.72           │
│ cb_person_default_on_file │ 32.30           │
│ loan_amnt                 │ 30.72           │
│ loan_intent               │ 29.90           │
│ person_emp_length         │ 3.56            │
└───────────────────────────┴─────────────────┘


Le relazioni risultano complessivamente economicamente interpretabili.
Nel modello, profili caratterizzati da maggiore incidenza del prestito
sul reddito, reddito più basso, presenza di precedenti default e altre
caratteristiche associate a maggiore rischio osservato tendono a ricevere
score inferiori.
Al contrario, caratteristiche associate empiricamente a profili meno
rischiosi tendono a produrre contributi più favorevoli allo score.
Tali relazioni rappresentano associazioni predittive apprese dal modello
e non devono essere interpretate come effetti causali.
Al contrario, una maggiore capacità reddituale e profili finanziariamente
più solidi determinano score più elevati.


##Credit Scorecard
Il modello logistico è stato trasformato in un Credit Score utilizzando
i seguenti parametri di scaling:
┌─────────────────────────────────┬──────────┐
│ Parametro                       │ Valore   │
├─────────────────────────────────┼──────────┤
│ Base Score                      │ 600      │
│ Base Odds (Good:Bad)            │ 50:1     │
│ Base PD                         │ 1.9608%  │
│ Points to Double the Odds (PDO) │ 20       │
│ Factor                          │ 28.8539  │
│ Offset                          │ 487.1229 │
└─────────────────────────────────┴──────────┘

La trasformazione mantiene esattamente l'ordinamento del rischio prodotto
dal modello:
Score maggiore → PD minore → rischio di credito minore
Score minore → PD maggiore → rischio di credito maggiore
La scorecard presenta inoltre una struttura additiva che permette di
scomporre lo score complessivo di ogni cliente in Base Points e contributi
specifici delle singole caratteristiche.

##Classi di rischio
La PD continua è stata successivamente trasformata in sei Risk Grades
illustrative:
┌──────────┬───────────────────┬────────────────┬──────────────────────────┐
│ Grade    │ Livello di rischio│ PD             │ Credit Score             │
├──────────┼───────────────────┼────────────────┼──────────────────────────┤
│ A        │ Very Low Risk     │ PD < 3%        │ Score > 587.42           │
│ B        │ Low Risk          │ 3% <= PD < 5%  │ 572.08 < Score <= 587.42 │
│ C        │ Moderate-Low Risk │ 5% <= PD < 10% │ 550.52 < Score <= 572.08 │
│ D        │ Moderate Risk     │ 10% <= PD < 20%│ 527.12 < Score <= 550.52 │
│ E        │ High Risk         │ 20% <= PD < 40%│ 498.82 < Score <= 527.12 │
│ F        │ Very High Risk    │ PD >= 40%      │ Score <= 498.82          │
└──────────┴───────────────────┴────────────────┴──────────────────────────┘
Le soglie candidate sono state valutate utilizzando le predizioni
Out-of-Fold del Development Sample, verificandone numerosità e monotonicità
del Default Rate, e successivamente congelate prima dell'applicazione
al Test Set.

##Validazione out-of-sample delle Risk Grades
Sul Test Set il Default Rate osservato cresce in maniera strettamente
monotona:
┌───────┬───────────────────┐
│ Grade │ Default Rate Test │
├───────┼───────────────────┤
│ A     │ 2.78%             │
│ B     │ 6.26%             │
│ C     │ 8.82%             │
│ D     │ 15.79%            │
│ E     │ 21.80%            │
│ F     │ 65.15%            │
└───────┴───────────────────┘
Si osserva quindi:
A → B → C → D → E → F

associato a un progressivo incremento del rischio di default.
La distribuzione della popolazione tra le classi risulta inoltre molto
stabile tra development sample e Test Set.

##Stabilità del modello
Il confronto tra Development Sample e Test Set evidenzia una forte
somiglianza delle distribuzioni all'interno dello split disponibile.
Il PSI della distribuzione delle PD è pari a circa 0.0017 e i PSI delle
singole feature risultano anch'essi estremamente contenuti.
Non emergono quindi shift materiali secondo il PSI e le soglie orientative
adottate.
Questa evidenza deve tuttavia essere interpretata considerando che Train
e Test provengono dallo stesso dataset originario.
L'analisi misura pertanto principalmente la sample stability all'interno
dello split disponibile e non costituisce una verifica della stabilità
temporale del modello rispetto a cambiamenti macroeconomici, variazioni
nella credit policy, population drift o differenti vintage di origination.
Una valutazione di questo tipo richiederebbe dati Out-of-Time relativi
a differenti periodi osservativi.

##Interpretabilità
Uno degli elementi centrali del modello è la trasparenza della scorecard.
Per ogni cliente:
Total Score = Base Points + somma dei Feature Points
e ciascun contributo può essere ricostruito attraverso:
Raw Value → Bin → WoE → Coefficiente Logistico → Points
È quindi possibile comprendere quali caratteristiche abbiano aumentato
o diminuito il Credit Score del singolo cliente, mantenendo un collegamento
diretto tra modello statistico e risultato finale della scorecard.

##Limitazioni
Il progetto utilizza un dataset pubblico e deve essere interpretato come
una dimostrazione metodologica di Credit Risk Modelling, non come un sistema
di rating regolamentare o un modello production-ready.
In particolare:
- loan_status non può essere automaticamente equiparato a una definizione
  regolamentare di default;
- non è disponibile una vera validazione Out-of-Time;
- il modello non stima esplicitamente PD PIT o TTC regolamentari;
- le Risk Grades A-F sono illustrative;
- non viene definito un cut-off definitivo di approvazione/rifiuto;
- non sono disponibili LGD, EAD, redditività, pricing e Risk Appetite;
- un framework completo di Model Governance, Monitoring e Fairness rimane
  al di fuori dello scope del dataset disponibile.

##Conclusione
Il progetto dimostra lo sviluppo end-to-end di una Credit Risk PD Scorecard,
partendo dai dati grezzi del cliente fino alla stima della Probability of
Default, alla costruzione del Credit Score e alla segmentazione della
popolazione in classi di rischio interpretabili.

Il modello finale combina:
-buona capacità discriminante;
-calibrazione complessivamente ragionevole;
-elevata stabilità all'interno del campione disponibile;
-driver di rischio economicamente interpretabili;
-scomposizione trasparente dello score a livello cliente;
-Risk Grades monotone anche out-of-sample.

Nel complesso, il progetto fornisce un framework trasparente e riproducibile
per dimostrare competenze pratiche nello sviluppo di modelli di
Credit Risk, Probability of Default e Credit Scorecard.
"""