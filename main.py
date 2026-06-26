"""
Script principal - Execução end-to-end
"""

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader

# Imports locais
from market_panel import build_panel
from market_panel.core.device import get_device
from models.neural_dsge import NeuralDSGE
from training.trainer import EconomicDataset, train_model
from analysis.validation import validate_latent_factors
from analysis.visualization import plot_latent_factors, plot_training_history, plot_shock_decomposition

import warnings
warnings.filterwarnings('ignore')

# Catálogos usados para este modelo
_CATALOG_MACRO = Path(__file__).parent / "market_panel/catalogs/macro_br.yaml"

# Mapeamento: unique_id (BCB) → coluna DSGE
_DSGE_SERIES_MAP = {
    "PIB_REAL":        "Y",   # SGS 22099 — PIB real encadeado
    "CONSUMO_FAMILIAS": "C",  # SGS 22100 — Consumo das famílias
    "FBCF":            "I",   # SGS 22102 — Formação Bruta de Capital Fixo
    "IPCA_MENSAL":     "pi",  # SGS 433   — IPCA variação mensal
    "SELIC_DIARIA":    "r",   # SGS 11    — Taxa Selic diária
}


def _load_macro_data(start: str, end: str, data_dir: str = "data") -> pd.DataFrame:
    """
    Busca séries BCB via build_panel e pivota para o formato DSGE wide [Y, C, I, pi, r].
    Retorna DataFrame com índice DatetimeIndex (frequência trimestral).
    """
    panel = build_panel(
        catalog_paths=[str(_CATALOG_MACRO)],
        start=start,
        end=end,
        data_dir=data_dir,
        lineage_filter="pipeline",
    )

    keep_ids = list(_DSGE_SERIES_MAP.keys())
    panel = panel[panel["unique_id"].isin(keep_ids)]

    wide = panel.pivot(index="ds", columns="unique_id", values="y")
    wide = wide.rename(columns=_DSGE_SERIES_MAP)[list(_DSGE_SERIES_MAP.values())]

    # Resample para trimestral (média dentro do trimestre)
    wide = wide.resample("QE").mean().dropna(how="all")

    # Log-linearização: Y, C, I ficam em log; pi e r permanecem em nível
    for col in ("Y", "C", "I"):
        wide[col] = np.log(wide[col].clip(lower=1e-6))

    return wide.dropna()


def main():
    """
    Pipeline completo:
    1. Coleta de dados
    2. Preparação
    3. Treinamento
    4. Validação
    5. Análises
    """

    print("=" * 80)
    print(" NEURAL-DSGE CHORINHO - Implementação Completa ".center(80, "="))
    print("=" * 80)

    # ===== CONFIGURAÇÃO =====
    device = get_device()
    config = {
        'device': device,
        'hidden_dim': 128,
        'n_shocks': 7,
        'alpha': 0.30,      # Share capital
        'delta': 0.025,     # Depreciação trimestral
        'beta': 0.99,       # Desconto trimestral
        'phi': 3.6,         # Custo ajustamento capital
        'n_epochs': 150,
        'lr': 1e-3,
        'batch_size': 1,
        'seq_len': 60
    }

    print(f"Configuração:")
    for k, v in config.items():
        print(f"  {k}: {v}")

    # ===== FASE 1: COLETA DE DADOS =====
    print("\n" + "=" * 80)
    print(" FASE 1: COLETA DE DADOS ".center(80))
    print("=" * 80)

    data = _load_macro_data(
        start='1999-04-01',
        end='2024-12-31',
        data_dir='data',
    )

    print(f"Dados coletados:")
    print(f"  Shape: {data.shape}")
    print(f"Período: {data.index[0]} até {data.index[-1]}")
    print(f"Variáveis: {list(data.columns)}")

    # Estatísticas
    #print(f"Estatísticas descritivas:")
    #print(data[['Y', 'C', 'I', 'pi', 'r']].describe())

    # ===== FASE 2: PREPARAÇÃO DOS DADOS =====
    print("\n" + "=" * 80)
    print(" FASE 2: PREPARAÇÃO DOS DADOS ".center(80))
    print("=" * 80)

    # Split train/val/test
    n_total = len(data)
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)

    train_data = data.iloc[:n_train]
    val_data = data.iloc[n_train:n_train + n_val]
    test_data = data.iloc[n_train + n_val:]

    print(f"Split de dados:")
    print(f"  Train: {len(train_data)} trimestres ({train_data.index[0]} a {train_data.index[-1]})")
    print(f"  Val:   {len(val_data)} trimestres ({val_data.index[0]} a {val_data.index[-1]})")
    print(f"  Test:  {len(test_data)} trimestres ({test_data.index[0]} a {test_data.index[-1]})")

    # Criar datasets
    train_dataset = EconomicDataset(train_data, seq_len=config['seq_len'])
    val_dataset = EconomicDataset(val_data, seq_len=config['seq_len'])
    test_dataset = EconomicDataset(test_data, seq_len=config['seq_len'])

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False)

    print(f"DataLoaders criados:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}")

    # ===== FASE 3: INICIALIZAÇÃO DO MODELO =====
    print("\n" + "=" * 80)
    print(" FASE 3: INICIALIZAÇÃO DO MODELO ".center(80))
    print("=" * 80)

    model = NeuralDSGE(config)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Modelo criado:")
    print(f"  Total de parâmetros: {n_params:,}")
    print(f"  Parâmetros treináveis: {n_trainable:,}")
    print(f"  Device: {config['device']}")

    # ===== FASE 4: TREINAMENTO =====
    print("\n" + "=" * 80)
    print(" FASE 4: TREINAMENTO ".center(80))
    print("=" * 80)

    model, history = train_model(model, train_loader, val_loader, config)

    # Plot training history
    plot_training_history(history, save_path='outputs/training_history.png')

    # ===== FASE 5: VALIDAÇÃO DE INTERPRETABILIDADE =====
    print("\n" + "=" * 80)
    print(" FASE 5: VALIDAÇÃO DE INTERPRETABILIDADE ".center(80))
    print("=" * 80)

    validation_results, all_passed = validate_latent_factors(
        model, test_loader, device=config['device']
    )

    # Salvar resultados
    val_df = pd.DataFrame(validation_results).T
    val_df.to_csv('outputs/validation_results.csv')
    print(f"Resultados salvos em: outputs/validation_results.csv")

    # ===== FASE 6: VISUALIZAÇÕES =====
    print("\n" + "=" * 80)
    print(" FASE 6: VISUALIZAÇÕES E ANÁLISES ".center(80))
    print("=" * 80)

    # Plot fatores latentes
    plot_latent_factors(model, test_loader, save_path='outputs/latent_factors.png')

    # Decomposição de choques
    test_batch = next(iter(test_loader))
    plot_shock_decomposition(
        model,
        test_batch['observables'].to(config['device']),
        variable='Y',
        save_path='outputs/shock_decomposition.png'
    )

    # ===== FASE 7: IMPULSE RESPONSE FUNCTIONS =====
    print("\n" + "=" * 80)
    print(" FASE 7: IMPULSE RESPONSE FUNCTIONS (IRF) ".center(80))
    print("=" * 80)

    print("\nCalculando IRFs...")

    model.eval()
    with torch.no_grad():
        baseline_obs = test_batch['observables'][0:1, :10, :].to(config['device'])
        baseline_output = model(baseline_obs, return_shocks=False)

        shocked_obs = baseline_obs.clone()
        shocked_output = model(shocked_obs, return_shocks=False)

        irf_Y = (shocked_output['latent_factors']['Y_implied'] -
                 baseline_output['latent_factors']['Y_implied'])

        print(f"  IRF do PIB após choque de +1% TFP:")
        print(f"    t=0: {irf_Y[0, 0].item():.4f}")
        print(f"    t=4: {irf_Y[0, 4].item():.4f}")
        print(f"    t=8: {irf_Y[0, 8].item():.4f}")

    # ===== FASE 8: EXPORTAR MODELO =====
    print("\n" + "=" * 80)
    print(" FASE 8: EXPORTAÇÃO ".center(80))
    print("=" * 80)

    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'validation_results': validation_results,
        'history': history
    }, 'outputs/chorinho_neural_complete.pt')

    print(f"\nModelo completo salvo em: outputs/chorinho_neural_complete.pt")

    # ===== RESUMO FINAL =====
    print("\n" + "=" * 80)
    print(" RESUMO FINAL ".center(80))
    print("=" * 80)

    print(f"\nPerformance:")
    print(f"  Melhor val_loss: {min(history['val_loss']):.4f}")
    print(f"  Epochs treinados: {len(history['train_loss'])}")

    print(f"\nInterpretabilidade:")
    passed_count = sum(1 for v in validation_results.values() if v['pass'])
    total_count = len(validation_results)
    print(f"  Testes passados: {passed_count}/{total_count}")
    print(f"  Status geral: {'APROVADO' if all_passed else 'REVISAR'}")

    print(f"\nArquivos gerados:")
    print(f"  • outputs/training_history.png")
    print(f"  • outputs/latent_factors.png")
    print(f"  • outputs/shock_decomposition.png")
    print(f"  • outputs/validation_results.csv")
    print(f"  • outputs/chorinho_neural_complete.pt")
    print(f"  • best_model.pt")

    print("\n" + "=" * 80)
    print(" CONCLUÍDO COM SUCESSO! ".center(80, "="))
    print("=" * 80)

    return model, data, validation_results


if __name__ == "__main__":
    os.makedirs('outputs', exist_ok=True)
    model, data, results = main()
