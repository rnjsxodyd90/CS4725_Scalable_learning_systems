import pandas as pd

def grouped_summary(df: pd.DataFrame, group_cols):
    return df.groupby(group_cols, dropna=False).agg(
        mean_max_accuracy=('max_accuracy','mean'), 
        std_max_accuracy=('max_accuracy','std'), 
        mean_final_accuracy=('final_accuracy','mean'), 
        std_final_accuracy=('final_accuracy','std'), 
        runs=('max_accuracy','count')
    ).reset_index()

def worst_case_maximal_accuracy(summary: pd.DataFrame, group_cols):
    required = set(group_cols+['attack','max_accuracy','final_accuracy'])
    
    missing = required-set(summary.columns)
    if missing: 
        raise ValueError(f'Missing columns for worst-case computation: {missing}')
    
    return summary.groupby(group_cols, dropna=False).agg(
        worst_case_maximal_accuracy=('max_accuracy','min'), 
        worst_case_final_accuracy=('final_accuracy','min'), 
        attacks_included=('attack', lambda x: ','.join(sorted(set(x)))), 
        num_attacks=('attack','nunique')
    ).reset_index()

def grouped_worst_case(worst_case: pd.DataFrame, group_cols):
    return worst_case.groupby(group_cols, dropna=False).agg(
        mean_worst_case_maximal_accuracy=('worst_case_maximal_accuracy','mean'), 
        std_worst_case_maximal_accuracy=('worst_case_maximal_accuracy','std'), 
        mean_worst_case_final_accuracy=('worst_case_final_accuracy','mean'), 
        std_worst_case_final_accuracy=('worst_case_final_accuracy','std'), 
        runs=('worst_case_maximal_accuracy','count')
    ).reset_index()
