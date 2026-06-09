def calculate_risk(ratio):
    if ratio < 0.05:
        return 'LOW'
    elif ratio < 0.15:
        return 'MEDIUM'
    return 'HIGH'
