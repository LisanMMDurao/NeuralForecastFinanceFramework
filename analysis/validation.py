"""
Validação de interpretabilidade dos fatores latentes
"""

import torch
import numpy as np
from scipy.stats import pearsonr

def validate_latent_factors(model, data_loader, device='cpu'):
    """
    Valida se fatores latentes são interpretáveis economicamente
    
    Returns:
        dict com resultados dos testes
        bool indicando se passou em todos
    """
    
    model.eval()
    
    all_factors = {
        'k': [], 'epsilon_a': [], 'v': [], 'w': [], 'mc': [],
        'q': [], 'n': [], 'psi': []
    }
    all_observables = []
    
    # Coletar todos os fatores
    with torch.no_grad():
        for batch in data_loader:
            obs = batch['observables'].to(device)
            outputs = model(obs, return_shocks=False)
            
            for key in all_factors.keys():
                all_factors[key].append(
                    outputs['latent_factors'][key].cpu().numpy()
                )
            all_observables.append(obs.cpu().numpy())
    
    # Concatenar
    for key in all_factors.keys():
        all_factors[key] = np.concatenate(all_factors[key], axis=0).flatten()
    
    obs = np.concatenate(all_observables, axis=0)
    Y = obs[:, :, 0].flatten()
    I = obs[:, :, 2].flatten()
    L = obs[:, :, 3].flatten()
    pi = obs[:, :, 5].flatten()
    
    # ===== TESTES DE INTERPRETABILIDADE =====
    results = {}
    
    # TEST 1: Capital cresce com investimento?
    corr_k_I, p_val = pearsonr(all_factors['k'], I)
    results['capital_investment'] = {
        'correlation': corr_k_I,
        'p_value': p_val,
        'expected': '> 0.7',
        'pass': corr_k_I > 0.7
    }
    
    # TEST 2: TFP é pro-cíclico?
    corr_tfp_Y, p_val = pearsonr(all_factors['epsilon_a'], Y)
    results['tfp_procyclical'] = {
        'correlation': corr_tfp_Y,
        'p_value': p_val,
        'expected': '> 0',
        'pass': corr_tfp_Y > 0
    }
    
    # TEST 3: Salário move com produtividade do trabalho?
    labor_prod = Y / (L + 1e-8)
    corr_w_prod, p_val = pearsonr(all_factors['w'], labor_prod)
    results['wage_productivity'] = {
        'correlation': corr_w_prod,
        'p_value': p_val,
        'expected': '> 0.7',
        'pass': corr_w_prod > 0.7
    }
    
    # TEST 4: Custo marginal correlaciona com inflação? (Phillips Curve)
    corr_mc_pi, p_val = pearsonr(all_factors['mc'], pi)
    results['phillips_curve'] = {
        'correlation': corr_mc_pi,
        'p_value': p_val,
        'expected': '> 0.2',
        'pass': corr_mc_pi > 0.2
    }
    
    # TEST 5: Capital é sempre positivo?
    k_positive = np.all(all_factors['k'] > 0)
    results['capital_positive'] = {
        'min_value': float(np.min(all_factors['k'])),
        'expected': '> 0',
        'pass': k_positive
    }
    
    # TEST 6: TFP tem média próxima de zero?
    tfp_mean = np.mean(all_factors['epsilon_a'])
    results['tfp_mean_zero'] = {
        'mean': float(tfp_mean),
        'expected': '≈ 0 (|mean| < 0.05)',
        'pass': np.abs(tfp_mean) < 0.05
    }
    
    # TEST 7: Prêmio de risco aumenta com alavancagem?
    leverage = all_factors['k'] / (all_factors['n'] + 1e-8)
    corr_psi_lev, p_val = pearsonr(all_factors['psi'], leverage)
    results['risk_premium_leverage'] = {
        'correlation': corr_psi_lev,
        'p_value': p_val,
        'expected': '> 0.5',
        'pass': corr_psi_lev > 0.5
    }
    
    # ===== SUMMARY =====
    all_passed = all(test['pass'] for test in results.values())
    
    print("\n" + "=" * 70)
    print("VALIDAÇÃO DE INTERPRETABILIDADE DOS FATORES LATENTES")
    print("=" * 70)
    
    for test_name, test_result in results.items():
        status = "✅ PASS" if test_result['pass'] else "❌ FAIL"
        print(f"\n{test_name.upper()}: {status}")
        for key, value in test_result.items():
            if key != 'pass':
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")
    
    print("\n" + "=" * 70)
    if all_passed:
        print("✅ TODOS OS TESTES PASSARAM - Fatores são interpretáveis!")
    else:
        n_failed = sum(1 for t in results.values() if not t['pass'])
        print(f"❌ {n_failed}/{len(results)} TESTES FALHARAM")
    print("=" * 70)
    
    return results, all_passed
