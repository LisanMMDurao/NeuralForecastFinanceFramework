"""
Visualizações das análises
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

def plot_latent_factors(model, data_loader, save_path='latent_factors.png'):
    """
    Plota evolução dos fatores latentes
    """
    model.eval()
    
    with torch.no_grad():
        # Pegar primeiro batch para exemplo
        batch = next(iter(data_loader))
        outputs = model(batch['observables'], return_shocks=False)
        factors = outputs['latent_factors']
        
        # Converter para numpy
        dates = batch['dates'][0].numpy() if 'dates' in batch else np.arange(factors['k'].shape[1])
        
        # Plot
        fig, axes = plt.subplots(4, 2, figsize=(15, 12))
        fig.suptitle('Fatores Latentes do Modelo Neural-DSGE', fontsize=16, fontweight='bold')
        
        # Capital
        axes[0, 0].plot(dates, factors['k'][0].cpu().numpy(), 'b-', linewidth=2)
        axes[0, 0].set_title('Capital (k)', fontweight='bold')
        axes[0, 0].set_ylabel('Log-desvio')
        axes[0, 0].grid(True, alpha=0.3)
        
        # TFP
        axes[0, 1].plot(dates, factors['epsilon_a'][0].cpu().numpy(), 'r-', linewidth=2)
        axes[0, 1].set_title('Produtividade (TFP)', fontweight='bold')
        axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[0, 1].set_ylabel('Desvio')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Salário Real
        axes[1, 0].plot(dates, factors['w'][0].cpu().numpy(), 'g-', linewidth=2)
        axes[1, 0].set_title('Salário Real (w)', fontweight='bold')
        axes[1, 0].set_ylabel('Log-desvio')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Custo Marginal
        axes[1, 1].plot(dates, factors['mc'][0].cpu().numpy(), 'm-', linewidth=2)
        axes[1, 1].set_title('Custo Marginal (mc)', fontweight='bold')
        axes[1, 1].axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='Markup = 0')
        axes[1, 1].set_ylabel('Nível')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Preço do Capital (Tobin's q)
        axes[2, 0].plot(dates, factors['q'][0].cpu().numpy(), 'c-', linewidth=2)
        axes[2, 0].set_title("Preço do Capital (Tobin's q)", fontweight='bold')
        axes[2, 0].axhline(y=0, color='k', linestyle='--', alpha=0.5)
        axes[2, 0].set_ylabel('Desvio')
        axes[2, 0].grid(True, alpha=0.3)
        
        # Net Worth
        axes[2, 1].plot(dates, factors['n'][0].cpu().numpy(), 'orange', linewidth=2)
        axes[2, 1].set_title('Patrimônio Líquido Empresarial (n)', fontweight='bold')
        axes[2, 1].set_ylabel('Nível')
        axes[2, 1].grid(True, alpha=0.3)
        
        # Prêmio de Risco
        axes[3, 0].plot(dates, factors['psi'][0].cpu().numpy(), 'purple', linewidth=2)
        axes[3, 0].set_title('Prêmio de Risco Financeiro (ψ)', fontweight='bold')
        axes[3, 0].set_ylabel('Spread (%)')
        axes[3, 0].grid(True, alpha=0.3)
        
        # Alavancagem
        leverage = factors['k'][0] / (factors['n'][0] + 1e-8)
        axes[3, 1].plot(dates, leverage.cpu().numpy(), 'brown', linewidth=2)
        axes[3, 1].set_title('Alavancagem (k/n)', fontweight='bold')
        axes[3, 1].axhline(y=1.2, color='k', linestyle='--', alpha=0.5, label='Target')
        axes[3, 1].set_ylabel('Razão')
        axes[3, 1].legend()
        axes[3, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Gráfico salvo em: {save_path}")
        plt.close()


def plot_training_history(history, save_path='training_history.png'):
    """
    Plota evolução do training
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Histórico de Treinamento', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss Total
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    axes[0, 0].set_title('Loss Total', fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Reconstruction Loss
    axes[0, 1].plot(epochs, history['Y_recon'], 'g-', label='PIB', linewidth=2)
    axes[0, 1].plot(epochs, history['pi_recon'], 'm-', label='Inflação', linewidth=2)
    axes[0, 1].set_title('Reconstruction Losses', fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('MSE')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Interpretability Losses
    axes[1, 0].plot(epochs, history['capital_positive'], 'c-', label='Capital +', linewidth=2)
    axes[1, 0].plot(epochs, history['tfp_mean'], 'orange', label='TFP Mean', linewidth=2)
    axes[1, 0].plot(epochs, history['mc_range'], 'purple', label='MC Range', linewidth=2)
    axes[1, 0].set_title('Interpretability Losses', fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Penalty')
    axes[1, 0].legend()
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Constraint Violations
    axes[1, 1].plot(epochs, history['monotonicity_penalty'], 'r-', label='Monotonicity', linewidth=2)
    axes[1, 1].set_title('Constraint Violations', fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Violation')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Gráfico salvo em: {save_path}")
    plt.close()


def plot_shock_decomposition(model, observables, variable='Y', save_path='shock_decomp.png'):
    """
    Decomposição histórica por choques
    """
    model.eval()
    
    with torch.no_grad():
        outputs = model(observables, return_shocks=True)
        
        if outputs['shocks']['epsilon'] is None:
            print("⚠️  Modelo não retornou choques")
            return
        
        shocks = outputs['shocks']['epsilon'][0].cpu().numpy()  # (n_shocks,)
        
    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    shock_names = [
        'Produtividade', 'Crédito Famílias', 'Crédito Firmas',
        'Monetário', 'Cost-Push', 'Gastos Gov.', 'Externo'
    ]
    
    x = np.arange(len(shock_names))
    colors = plt.cm.Set3(np.linspace(0, 1, len(shock_names)))
    
    bars = ax.bar(x, shocks[:len(shock_names)], color=colors, edgecolor='black', linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(shock_names, rotation=45, ha='right')
    ax.set_ylabel('Contribuição', fontsize=12)
    ax.set_title(f'Decomposição de Choques - {variable}', fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.8)
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Gráfico salvo em: {save_path}")
    plt.close()
