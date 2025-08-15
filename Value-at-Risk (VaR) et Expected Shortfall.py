# -*- coding: utf-8 -*-
"""
Created on Tue Aug 12 12:18:58 2025

@author: Youssef
"""

"""
la VaR est une mesure statistique qui quantifie le risque de perte sur un portefeuille ou un actif
 pour un niveau de confiance ou un horizon temporel donné
 (1) METHODE HISTORIQUE
     utulise les donnees passees pour estimer les pertes futures
         (+) pas d'hypothese sur la distribution
         (-) ne capture pas le risque extrème observé
         
(2) METHODE PARAMETRIQUE
    suppose que les rendements suivent une loi normale
        (+) simple a calculer
        (-) sous estime le risque si les rendements ne sont pas normaux
        
(3) SIMULATION MONTE CARLO
    Genere des scenarios aleatoires base sur un modele Sto
        (+) flexible peut integrer des effets non lineaires
        (-) couteux en calcul
        
Expected Shortfall (ES) / Conditional VaR (CVaR) est mesure complementaire a la VaR qui donne la perte moyenne dans les pires cas
"""
## Data manipulation
import numpy as np
import pandas as pd

## Data fetching
import yfinance as yf

# Visualization
import matplotlib.pyplot as plt

#calcul la densite de x et la distribution normale de la quantile
from scipy.stats import norm


class RiskMetrics:
    """
    Classe pour calculer la Value-at-Risk (VaR) et l'Expected Shortfall (ES)
    avec les methodes :
    - Historique
    - Paramétrique (distribution normale)
    - Monte Carlo
    """
    def __init__(self, returns, confidence_level=0.95):
        #Définit le constructeur de la classe
        #prend deux parametres : returns rendement financier via numpu/pandas
        #confidence level est le niveau de confiance
        """
    Initialise la classe avec les données de rendements
    
    Paramètres:
    returns (pd.Series/array): Série temporelle des rendements
    confidence_level (float): Niveau de confiance pour VaR/ES (par défaut 95%)
        """
        self.returns = np.asarray(returns)
        #transforme en array
        self.confidence_level = confidence_level
        #stocke le niveau de confiance en pourcentage
        self.alpha = 1 - confidence_level
        #calcul le alpha
        
    def historical_var(self): #on va calculer la VaR historique, self permet d'acceder aux attributs de linstance
        var=np.percentile(self.returns , self.alpha*100)
        return var
    
    def historical_es(self) : #calcul de la ES historique
        var_threshold=self.historical_var()
        #calcul seuil VaR historique
        #va retourner le pire rendement par appport a alpha
        es=self.returns[self.returns<= var_threshold].mean()
        #on va filtrer les rendements
        return es
    
    def parametric_var(self, mu=None, sigma=None)  : #VaR parameterique en supposant que les rendements suivent une distribution normale
    #self reference instance de classe
    #mu et sigma calculé sur les rendements
        mu=np.mean(self.returns) if mu is None else mu
        #moyenne empirique des rendements
        #si on precise directement la valeur de mu on l'utilise directement
        sigma=np.std(self.returns) if sigma is None else sigma 
        #ecart type empirique
        #si on precise directement la valeur de sigma on l'utilise directement
        return norm.ppf(self.alpha, mu, sigma) #fonction quantile

    def parameteric_es(self, distribution='normal'):
        if distribution == 'normal' : #si on suit une distribution normale
            mu=np.mean(self.returns)
            #calcul de la moyenne 
            sigma=np.std(self.returns)
            #calcul de lecart type
            var= self.parameteric_var()
            #calcul de la var en utilisant les parametres mu et sigma 
            #VaR= mu + sigma*(ppf(alpha))
            es = mu - sigma * (norm.pdf(norm.ppf(self.alpha)) / self.alpha)
            #formule de ES sous distribution normale
        else:
            raise ValueError("distribution non normale")
        return es

    def monte_carlo_var(self, n_simulation=1000, days=1): 
        mu=np.mean(self.returns)
        sigma=np.std(self.returns)
        simulation=np.random.normal(mu, sigma,(days, n_simulation))
        #np.random.normal genere une matrice de taille (days, n_simulation) avec des rendement aleatoires suivnt la loi normale
        portfolio_returns=np.cumprod(simulation+1, axis=0)-1
        #Effet simulation du porte feuille jour apres jour
        #np.cumprod calcule le produit cummule 
        #+1 convertir les facteurs de croissance 
        #axis represente les jours avec axis=0 produit cummule sur les colonnes
        #-1 reconvertir les facteurs de croissance en rendement cummules
        final_returns=portfolio_returns[-1, : ]
        #selectionne le dernier jour -1 pour chaque simulation
        var=np.percentile(self.returns , self.alpha*100)
        #calcul le quantile correspondant a alpha 
        
    def monte_carlo_es(self, n_simulation=1000, days=1):
        var=self.monte_carlo_var(n_simulation, days)
        mu=np.mean(self.returns)
        sigma=np.std(self.returns)
        simulation=np.random.normal(mu, sigma,(days, n_simulation))
        portfolio_returns = np.cumprod(simulation + 1, axis=0) - 1
        final_returns = portfolio_returns[-1, :]
        es = final_returns[final_returns <= var].mean()
        return es
                
    def plot_results(self):
        #1 un histogramme des rendements
        #2 des lignes verctacles pour la VaR et la ES
        #3une courbe de densité normale théorique
        plt.figure(figsize=(12, 6))
        
        # Histogramme des rendements
        plt.hist(self.returns, bins=50, density=True, alpha=0.6, color='g')
        #bins=50 : Nombre de barres pour discrétiser la distribution
        #density=True : Normalise l'histogramme pour comparer avec la PDF
        #alpha=0.6 : Transparence pour voir les superpositions
        #color='g' : Couleur verte
        
        # Lignes pour VaR et ES
        methods = ['historical', 'parametric']
        colors = ['r', 'b', 'purple']
        
        for i, method in enumerate(methods):
            var = getattr(self, f'{method}_var')()
            es = getattr(self, f'{method}_es')()
            
            plt.axvline(x=var, color=colors[i], linestyle='--', 
                        label=f'{method} VaR: {var:.4f}')
            plt.axvline(x=es, color=colors[i], linestyle=':', 
                        label=f'{method} ES: {es:.4f}')
            #getattr Mécanisme dynamique pour appeler :self.historical_var() quand method='historical' self.parametric_var() quand method='parametric'
        
        # Courbe de densité normale
        x = np.linspace(min(self.returns), max(self.returns), 100)
        mu, sigma = np.mean(self.returns), np.std(self.returns)
        plt.plot(x, norm.pdf(x, mu, sigma), 'k-', linewidth=2)
        
        plt.title(f'Distribution des rendements avec VaR et ES (niveau {self.confidence_level})')
        plt.xlabel('Rendements')
        plt.ylabel('Densité')
        plt.legend()
        plt.show()

# Exemple d'utilisation
if __name__ == "__main__":
    # Téléchargement des données (exemple avec Apple)
    ticker = "AAPL"
    data = yf.download(ticker, start="2020-01-01", end="2023-01-01")
    returns = data['Adj Close'].pct_change().dropna()
    
    # Initialisation de la classe RiskMetrics
    risk = RiskMetrics(returns, confidence_level=0.95)
    
    # Calcul des différentes mesures de risque
    print(f"Historical VaR: {risk.historical_var():.4f}")
    print(f"Historical ES: {risk.historical_es():.4f}")
    print(f"Parametric VaR (normal): {risk.parametric_var():.4f}")
    print(f"Parametric ES (normal): {risk.parametric_es():.4f}")
    print(f"Monte Carlo VaR: {risk.monte_carlo_var():.4f}")
    print(f"Monte Carlo ES: {risk.monte_carlo_es():.4f}")
    
    # Visualisation
    risk.plot_results()    












