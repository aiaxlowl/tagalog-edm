"""
Inter-Rater Reliability Analysis Module

This module provides functionality for analyzing inter-annotator agreement on music emotion labels.
It includes Fleiss' Kappa calculation, confusion matrix generation, and visualization utilities.

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, List
from pathlib import Path
from statsmodels.stats.inter_rater import fleiss_kappa
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Emotion labels mapping
EMOTION_LABELS = {
    0: 'Happy',
    1: 'Sad',
    2: 'Angry',
    3: 'Relaxed'
}

TITLE_ARTIST_COLUMNS = ['SONG TITLE', 'ARTIST']
EMOTION_COLUMNS = ['Happy', 'Sad', 'Angry', 'Relaxed']
ANNOTATOR_COLUMNS = ['Annotator 1', 'Annotator 2', 'Annotator 3']


def load_annotated_data(filepath: str) -> pd.DataFrame:
    """
    Load annotated dataset from Excel file.
    
    Expected columns:
    - Title, Artist, Lyrics (columns A-C)
    - Annotator 1, Annotator 2, Annotator 3 (columns D-F, labels 0-3)
    - Happy, Sad, Angry, Relaxed (columns G-J, frequency counts)
    
    Args:
        filepath: Path to the songs_with_labels.xlsx file
        
    Returns:
        pd.DataFrame: Loaded dataset with all columns
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If required columns are missing
    """
    logger.info(f"Loading annotated data from: {filepath}")
    
    if not Path(filepath).exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    df = pd.read_excel(filepath)
    
    # Validate required columns
    required_cols = ANNOTATOR_COLUMNS + EMOTION_COLUMNS
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    logger.info(f"Successfully loaded {len(df)} songs")
    return df


def prepare_rater_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Prepare data matrix for Fleiss' Kappa calculation.
    
    Fleiss' Kappa requires a matrix where:
    - Each row represents a subject (song)
    - Each column represents a category (emotion)
    - Values are the count of raters choosing that category
    
    Args:
        df: DataFrame with annotator columns (0-3 labels)
        
    Returns:
        np.ndarray: Matrix of shape (n_songs, n_categories) with counts
    """
    logger.info("Preparing rater matrix for Fleiss' Kappa calculation")
    
    n_songs = len(df)
    n_categories = len(EMOTION_LABELS)
    rater_matrix = np.zeros((n_songs, n_categories))
    
    # For each song, count how many annotators chose each emotion
    for idx, row in df.iterrows():
        for col in ANNOTATOR_COLUMNS:
            emotion_label = int(row[col])
            if 0 <= emotion_label < n_categories:
                rater_matrix[idx, emotion_label] += 1
    
    logger.info(f"Rater matrix shape: {rater_matrix.shape}")
    return rater_matrix


def calculate_fleiss_kappa(df: pd.DataFrame) -> Tuple[float, str]:
    """
    Calculate Fleiss' Kappa for inter-rater reliability.
    
    Interpretation guidelines:
    - < 0: Poor agreement
    - 0.0 - 0.20: Slight agreement
    - 0.21 - 0.40: Fair agreement
    - 0.41 - 0.60: Moderate agreement
    - 0.61 - 0.80: Substantial agreement
    - 0.81 - 1.00: Almost perfect agreement
    
    Args:
        df: DataFrame with annotator columns
        
    Returns:
        Tuple of (kappa_score, interpretation_string)
    """
    logger.info("Calculating Fleiss' Kappa")
    
    rater_matrix = prepare_rater_matrix(df)
    kappa = fleiss_kappa(rater_matrix, method='fleiss')
    
    # Interpret kappa score
    if kappa < 0:
        interpretation = "Poor Agreement"
    elif kappa <= 0.20:
        interpretation = "Slight Agreement"
    elif kappa <= 0.40:
        interpretation = "Fair Agreement"
    elif kappa <= 0.60:
        interpretation = "Moderate Agreement"
    elif kappa <= 0.80:
        interpretation = "Substantial Agreement"
    else:
        interpretation = "Almost Perfect Agreement"
    
    logger.info(f"Fleiss' Kappa: {kappa:.4f} ({interpretation})")
    return kappa, interpretation


def generate_pairwise_confusion_matrices(
    df: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate confusion matrices for all annotator pairs.
    
    Creates three pairwise comparisons:
    - Annotator 1 vs Annotator 2
    - Annotator 1 vs Annotator 3
    - Annotator 2 vs Annotator 3
    
    Args:
        df: DataFrame with annotator columns
        
    Returns:
        Tuple of three confusion matrices (4x4 each)
    """
    logger.info("Generating pairwise confusion matrices")
    
    n_categories = len(EMOTION_LABELS)
    
    # Initialize confusion matrices
    pairs = [
        ('Annotator 1', 'Annotator 2'),
        ('Annotator 1', 'Annotator 3'),
        ('Annotator 2', 'Annotator 3')
    ]
    
    confusion_matrices = []
    
    for annotator_a, annotator_b in pairs:
        cm = np.zeros((n_categories, n_categories))
        
        for idx, row in df.iterrows():
            label_a = int(row[annotator_a])
            label_b = int(row[annotator_b])
            
            if 0 <= label_a < n_categories and 0 <= label_b < n_categories:
                cm[label_a, label_b] += 1
        
        confusion_matrices.append(cm)
        logger.info(f"{annotator_a} vs {annotator_b}: {int(cm.sum())} comparisons")
    
    return confusion_matrices[0], confusion_matrices[1], confusion_matrices[2]


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    figsize: Tuple[int, int] = (8, 6),
    cmap: str = 'Blues',
    save_path: str = None
) -> plt.Figure:
    """
    Plot a confusion matrix as a heatmap with consistent styling.
    
    Args:
        cm: Confusion matrix (4x4)
        title: Title for the plot
        figsize: Figure size (width, height)
        cmap: Colormap name
        save_path: Optional path to save the figure
        
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    logger.info(f"Creating confusion matrix plot: {title}")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create heatmap with consistent styling
    sns.heatmap(
        cm,
        annot=True,
        fmt='.0f',
        cmap=cmap,
        cbar_kws={'label': 'Frequency'},
        xticklabels=[EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))],
        yticklabels=[EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))],
        ax=ax,
        linewidths=1,
        linecolor='gray',
        annot_kws={'fontsize': 11, 'fontweight': 'bold'}
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(axis='both', labelsize=11)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to: {save_path}")
    
    return fig


def calculate_agreement_by_emotion(
    df: pd.DataFrame,
    cm: np.ndarray
) -> Dict[str, float]:
    """
    Calculate per-emotion agreement metrics from confusion matrix diagonal.
    
    Args:
        df: Original DataFrame
        cm: Confusion matrix
        
    Returns:
        Dict mapping emotion name to agreement percentage
    """
    logger.info("Calculating per-emotion agreement metrics")
    
    agreement_metrics = {}
    total_comparisons = cm.sum()
    
    for idx, emotion_name in EMOTION_LABELS.items():
        diagonal_value = cm[idx, idx]
        row_sum = cm[idx, :].sum()
        
        if row_sum > 0:
            agreement_pct = (diagonal_value / row_sum) * 100
        else:
            agreement_pct = 0
        
        agreement_metrics[emotion_name] = agreement_pct
        logger.info(f"{emotion_name}: {agreement_pct:.2f}% agreement")
    
    return agreement_metrics


def generate_reliability_report(
    df: pd.DataFrame,
    output_filepath: str = None,
    figdir: str = None
) -> Dict:
    """
    Generate comprehensive reliability analysis report.
    
    Args:
        df: DataFrame with annotator labels and emotion counts
        output_filepath: Path to save results Excel file
        figdir: Directory to save confusion matrix plots
        
    Returns:
        Dict containing all reliability metrics
    """
    logger.info("=" * 60)
    logger.info("INTER-RATER RELIABILITY ANALYSIS REPORT")
    logger.info("=" * 60)
    
    # 1. Calculate Fleiss' Kappa
    kappa, interpretation = calculate_fleiss_kappa(df)
    logger.info(f"\n1. FLEISS' KAPPA")
    logger.info(f"   Score: {kappa:.4f}")
    logger.info(f"   Interpretation: {interpretation}")
    
    # 2. Generate confusion matrices
    logger.info(f"\n2. CONFUSION MATRICES")
    cm_1v2, cm_1v3, cm_2v3 = generate_pairwise_confusion_matrices(df)
    
    # 3. Calculate per-emotion agreement
    logger.info(f"\n3. PER-EMOTION AGREEMENT")
    agreement_1v2 = calculate_agreement_by_emotion(df, cm_1v2)
    agreement_1v3 = calculate_agreement_by_emotion(df, cm_1v3)
    agreement_2v3 = calculate_agreement_by_emotion(df, cm_2v3)
    
    # 4. Calculate overall agreement percentage
    total_pairs = len(df) * 3  # 3 pairwise comparisons per song
    agreements = sum([cm_1v2[i, i] for i in range(4)]) + \
                sum([cm_1v3[i, i] for i in range(4)]) + \
                sum([cm_2v3[i, i] for i in range(4)])
    overall_agreement = (agreements / total_pairs) * 100
    
    logger.info(f"   Overall Agreement: {overall_agreement:.2f}%")
    
    # 5. Create visualizations
    if figdir:
        Path(figdir).mkdir(parents=True, exist_ok=True)
        plot_confusion_matrix(
            cm_1v2,
            'Confusion Matrix: Annotator 1 vs Annotator 2',
            save_path=f'{figdir}/cm_annotator1_vs_annotator2.png'
        )
        plot_confusion_matrix(
            cm_1v3,
            'Confusion Matrix: Annotator 1 vs Annotator 3',
            save_path=f'{figdir}/cm_annotator1_vs_annotator3.png'
        )
        plot_confusion_matrix(
            cm_2v3,
            'Confusion Matrix: Annotator 2 vs Annotator 3',
            save_path=f'{figdir}/cm_annotator2_vs_annotator3.png'
        )
        logger.info(f"   Visualizations saved to: {figdir}")
    
    # 6. Prepare results dictionary
    results = {
        'fleiss_kappa': kappa,
        'kappa_interpretation': interpretation,
        'overall_agreement_pct': overall_agreement,
        'n_songs': len(df),
        'n_annotators': 3,
        'agreement_1v2': agreement_1v2,
        'agreement_1v3': agreement_1v3,
        'agreement_2v3': agreement_2v3,
        'confusion_matrices': {
            '1v2': cm_1v2,
            '1v3': cm_1v3,
            '2v3': cm_2v3
        }
    }
    
    # 7. Save results to Excel
    if output_filepath:
        _save_results_to_excel(df, results, output_filepath)
    
    logger.info("=" * 60)
    logger.info("ANALYSIS COMPLETE")
    logger.info("=" * 60)
    
    return results


def _save_results_to_excel(
    df: pd.DataFrame,
    results: Dict,
    output_filepath: str
) -> None:
    """
    Save reliability metrics and summary to Excel file.
    
    Creates multiple sheets:
    - Summary: Key metrics and interpretation
    - Per-Emotion Agreement: Detailed agreement by emotion
    - Data Summary: Original data with annotator labels
    
    Args:
        df: Original DataFrame with annotations
        results: Dictionary of reliability metrics
        output_filepath: Path to save Excel file
    """
    logger.info(f"Saving results to: {output_filepath}")
    
    with pd.ExcelWriter(output_filepath, engine='openpyxl') as writer:
        # Sheet 1: Summary Metrics
        summary_data = {
            'Metric': [
                'Fleiss\' Kappa Score',
                'Kappa Interpretation',
                'Overall Agreement (%)',
                'Number of Songs',
                'Number of Annotators'
            ],
            'Value': [
                f"{results['fleiss_kappa']:.4f}",
                results['kappa_interpretation'],
                f"{results['overall_agreement_pct']:.2f}",
                results['n_songs'],
                results['n_annotators']
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        # Sheet 2: Per-Emotion Agreement
        emotion_agreement_data = {
            'Emotion': list(EMOTION_LABELS.values()),
            'Annotator_1_vs_2': [results['agreement_1v2'][e] for e in EMOTION_LABELS.values()],
            'Annotator_1_vs_3': [results['agreement_1v3'][e] for e in EMOTION_LABELS.values()],
            'Annotator_2_vs_3': [results['agreement_2v3'][e] for e in EMOTION_LABELS.values()]
        }
        emotion_df = pd.DataFrame(emotion_agreement_data)
        emotion_df.to_excel(writer, sheet_name='Per-Emotion Agreement', index=False)
        
        # Sheet 3: Data Summary with emotion counts
        data_summary = df[TITLE_ARTIST_COLUMNS + ANNOTATOR_COLUMNS + EMOTION_COLUMNS].copy()
        data_summary.to_excel(writer, sheet_name='Data Summary', index=False)
    
    logger.info(f"Results successfully saved to: {output_filepath}")


def print_reliability_summary(results: Dict) -> None:
    """
    Print a formatted summary of reliability analysis results.
    
    Args:
        results: Dictionary containing reliability metrics
    """
    print("\n" + "=" * 70)
    print("INTER-RATER RELIABILITY ANALYSIS SUMMARY")
    print("=" * 70)
    
    print(f"\nFleiss' Kappa Score: {results['fleiss_kappa']:.4f}")
    print(f"Interpretation: {results['kappa_interpretation']}")
    print(f"\nOverall Agreement: {results['overall_agreement_pct']:.2f}%")
    print(f"Dataset Size: {results['n_songs']} songs")
    print(f"Annotators: {results['n_annotators']}")
    
    print("\nPER-EMOTION AGREEMENT (% Agreement):")
    print("-" * 70)
    print(f"{'Emotion':<15} {'Annotator 1 vs 2':<20} {'Annotator 1 vs 3':<20} {'Annotator 2 vs 3':<20}")
    print("-" * 70)
    
    for emotion in EMOTION_LABELS.values():
        a12 = results['agreement_1v2'].get(emotion, 0)
        a13 = results['agreement_1v3'].get(emotion, 0)
        a23 = results['agreement_2v3'].get(emotion, 0)
        print(f"{emotion:<15} {a12:>18.2f}% {a13:>18.2f}% {a23:>18.2f}%")
    
    print("=" * 70 + "\n")


def save_reliability_results(
    df: pd.DataFrame,
    kappa_score: float,
    kappa_interpretation: str,
    cm_1v2: np.ndarray,
    cm_1v3: np.ndarray,
    cm_2v3: np.ndarray,
    agreement_1v2: Dict,
    agreement_1v3: Dict,
    agreement_2v3: Dict,
    output_filepath: str = None,
    figdir: str = None
) -> None:
    """
    Save pre-calculated reliability metrics to Excel file without recalculation.
    
    Args:
        df: DataFrame with annotator labels and emotion counts
        kappa_score: Pre-calculated Fleiss' Kappa score
        kappa_interpretation: Interpretation of kappa score
        cm_1v2: Confusion matrix for annotators 1 vs 2
        cm_1v3: Confusion matrix for annotators 1 vs 3
        cm_2v3: Confusion matrix for annotators 2 vs 3
        agreement_1v2: Per-emotion agreement dict for pair 1v2
        agreement_1v3: Per-emotion agreement dict for pair 1v3
        agreement_2v3: Per-emotion agreement dict for pair 2v3
        output_filepath: Path to save results Excel file
        figdir: Directory to save confusion matrix plots
    """
    # Calculate overall agreement percentage
    total_comparisons = len(df) * 3  # 3 pairwise comparisons per song
    agreements = sum([cm_1v2[i, i] for i in range(4)]) + \
                sum([cm_1v3[i, i] for i in range(4)]) + \
                sum([cm_2v3[i, i] for i in range(4)])
    overall_agreement = (agreements / total_comparisons) * 100
    
    # Create visualizations if needed
    if figdir:
        Path(figdir).mkdir(parents=True, exist_ok=True)
        plot_confusion_matrix(
            cm_1v2,
            'Confusion Matrix: Annotator 1 vs Annotator 2',
            save_path=f'{figdir}/cm_annotator1_vs_annotator2.png'
        )
        plot_confusion_matrix(
            cm_1v3,
            'Confusion Matrix: Annotator 1 vs Annotator 3',
            save_path=f'{figdir}/cm_annotator1_vs_annotator3.png'
        )
        plot_confusion_matrix(
            cm_2v3,
            'Confusion Matrix: Annotator 2 vs Annotator 3',
            save_path=f'{figdir}/cm_annotator2_vs_annotator3.png'
        )
        logger.info(f"Visualizations saved to: {figdir}")
    
    # Save results to Excel
    if output_filepath:
        results = {
            'fleiss_kappa': kappa_score,
            'kappa_interpretation': kappa_interpretation,
            'overall_agreement_pct': overall_agreement,
            'n_songs': len(df),
            'n_annotators': 3,
            'agreement_1v2': agreement_1v2,
            'agreement_1v3': agreement_1v3,
            'agreement_2v3': agreement_2v3
        }
        _save_results_to_excel(df, results, output_filepath)
        logger.info(f"Reliability results saved to: {output_filepath}")
        
        print(f"\nResults saved to: {output_filepath}")
        print(f"Overall Agreement: {overall_agreement:.2f}%")
