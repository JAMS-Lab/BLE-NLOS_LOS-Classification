from experiments.dispatch import run

if __name__ == '__main__':
    run({
        'hpd_only': ('HPD_ONLY',),
        'ablations': ('RAW_CFR79', 'COHERENT_MEAN', 'DUAL_RM_ONLY', 'SINGLE_RM'),
    })
