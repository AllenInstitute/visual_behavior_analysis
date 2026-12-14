import os
#import umap
import random
from weakref import ref
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from scipy import signal
from scipy.spatial.distance import cdist, pdist
import re

from sklearn.cluster import KMeans
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multicomp import MultiComparison

from visual_behavior.visualization.ophys.platform_paper_figures import plot_response_heatmaps_for_conditions
import visual_behavior.visualization.utils as utils
import visual_behavior.data_access.loading as loading
from visual_behavior_glm import GLM_visualization_tools as gvt

from visual_behavior_glm import GLM_clustering as glm_clust  # noqa E501

from visual_behavior.dimensionality_reduction.clustering import processing
from visual_behavior.dimensionality_reduction.clustering.processing import get_cluster_density, get_cre_lines, get_cell_type_for_cre_line

import seaborn as sns
sns.set_context('notebook', font_scale=1.5, rc={'lines.markeredgewidth': 2})


### convenience functions for plotting ###

def get_cluster_order():
    cluster_order = [1, 2, 3, 4, 5, 8, 7, 11, 12, 6, 10, 9]
    return cluster_order

def get_clusters_with_min_cells(cluster_meta, min_cells=9):
    cluster_counts = cluster_meta['cluster_id'].value_counts()
    clusters_to_keep = cluster_counts[cluster_counts>min_cells].index.values
    return np.sort(clusters_to_keep)

def get_abbreviated_experience_levels(experience_levels):
    """
    converts experience level names (ex: 'Novel >1') into short hand versions (ex: 'N>1')
    abbreviated names are returned in the same order as provided in experience_levels
    """
    exp_level_abbreviations = [exp_level.split(' ')[0][0] if len(exp_level.split(' ')) == 1 else exp_level.split(' ')[0][0] + exp_level.split(' ')[1][:2] for exp_level in experience_levels]
    # exp_level_abbreviations = ['F', 'N', 'N+']
    return exp_level_abbreviations


def get_abbreviated_features(features):
    """
    converts GLM feature names (ex: 'Behavioral') into first letter capitalized short hand versions (ex: 'B')
    'all-images' gets converted to 'I' for Images
    abbreviated names are returned in the same order as provided in features
    """
    # get first letter of each feature name and capitalize it
    feature_abbreviations = [feature[0].upper() for feature in features]
    # change the "A" for "all-images" to "I" for "images" instead
    if 'A' in feature_abbreviations:
        feature_abbreviations[feature_abbreviations.index('A')] = 'I'
    return feature_abbreviations


def get_abbreviated_location(location, abbrev_layer=True):
    """
    converts formal area names (ex: 'VISp') into field standards (ex: 'V1')
    and depth strings (ex: 'upper') into the capitalized first letter (ex: 'U')
    only works when location is targeted_structure or depth or both
    """
    if len(location.split('_')) == 2:
        if 'VISl' in location:
            area = 'LM'
        elif 'VISp' in location:
            area = 'V1'
        else:
            area = location.split('_')[0]
        if abbrev_layer:
            if 'lower' in location:
                depth = 'L'
            elif 'upper' in location:
                depth = 'U'
            else:
                depth = location.split('_')[1]
        else:
            depth = location.split('_')[1]
        loc_abbrev = area + '-' + depth
    elif len(location.split('_')) == 1:
        if 'VISl' in location:
            loc = 'LM'
        elif 'VISp' in location:
            loc = 'V1'
        else:
            loc = location
        if abbrev_layer:
            if 'lower' in location:
                loc = 'L'
            elif 'upper' in location:
                loc = 'U'
            else:
                loc = location
        else:
            loc = location
        loc_abbrev = loc

    return loc_abbrev

def standardize_axes_fontsize(ax):
    """
    Sets axis titles and x, y labels to font 12
    Sets x and y ticklabels to 10
    :param ax:
    :return: ax
    """
    # set font sizes for ticks and labels
    for item in ([ax.title, ax.xaxis.label, ax.yaxis.label]):
        item.set_fontsize(12)
    for item in (ax.get_xticklabels() + ax.get_yticklabels()):
        item.set_fontsize(10)
    return ax



def get_feature_colors_and_labels():
    c = sns.color_palette()
    feature_colors = [c[2], c[9], c[8], c[1] ]

    feature_labels_dict = {'all-images': 'images',
                         'omissions': 'omissions',
                         'task': 'task',
                          'behavioral': 'behavior',}
    return feature_colors, feature_labels_dict


def get_feature_colors_with_gray():
    feature_colors, feature_labels_dict = get_feature_colors_and_labels()
    feature_colors = [(0.5, 0.5, 0.5)] + feature_colors
    return feature_colors


def get_cluster_colors_dict():  
    cluster_colors_dict = {1: (0.5, 0.5, 0.5),
                       2: (0.3333333333333333, 0.6588235294117647, 0.40784313725490196),
                       3: (0.3333333333333333, 0.6588235294117647, 0.40784313725490196),
                       4: (0.3333333333333333, 0.6588235294117647, 0.40784313725490196),
                       5: (0.3333333333333333, 0.6588235294117647, 0.40784313725490196),
                       6: (0.3333333333333333, 0.6588235294117647, 0.40784313725490196),
                       7: (0.3333333333333333, 0.6588235294117647, 0.40784313725490196),
                       8: (0.39215686274509803, 0.7098039215686275, 0.803921568627451),
                       9: (0.39215686274509803, 0.7098039215686275, 0.803921568627451),
                       10: (0.8, 0.7254901960784313, 0.4549019607843137),
                       11: (0.8, 0.7254901960784313, 0.4549019607843137),
                       12: (0.8666666666666667, 0.5176470588235295, 0.3215686274509804)}
    return cluster_colors_dict


### basic cluster output plots ###

def plot_feature_matrix_for_cre_lines(feature_matrix, cell_metadata, use_abbreviated_labels=False, save_dir=None, folder=None):
    """
    plots the feature matrix used for clustering where feature matrix consists of cell_specimen_ids as rows,
    and features x experience levels as columns, for cells matched across experience levels
    :param feature_matrix:
    :param cell_metadata: table with cell_specimen_id as index and metadata as columns
    :param save_dir: directory to save plot
    :param folder:
    :return:
    """
    # check if there are negative values in feature_matrix, if so, use diff cmap and set vmin to -1
    if len(np.where(feature_matrix < 0)[0]) > 0:
        vmin = -1
        cmap = 'RdBu'
    else:
        vmin = 0
        cmap = 'Blues'

    figsize = (15, 5)
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for i, cre_line in enumerate(get_cre_lines(cell_metadata)):
        data = processing.get_feature_matrix_for_cre_line(feature_matrix, cell_metadata, cre_line)
        ax[i] = sns.heatmap(data.values, cmap=cmap, ax=ax[i], vmin=vmin, vmax=1,
                            robust=True, cbar_kws={"drawedges": False, "shrink": 0.7, "label": 'coding score'})
        for x in [3, 6, 9]:
            ax[i].axvline(x=x, ymin=0, ymax=data.shape[0], color='gray', linestyle='--', linewidth=1)
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cell_metadata))
        ax[i].set_ylabel('cells')
        ax[i].set_ylim(0, data.shape[0])
        ax[i].set_yticks([0, data.shape[0]])
        ax[i].set_yticklabels((0, data.shape[0]), fontsize=14)
        ax[i].set_ylim(ax[i].get_ylim()[::-1])  # flip y axes so larger clusters are on top
        ax[i].set_xlabel('')
        ax[i].set_xlim(0, data.shape[1])
        ax[i].set_xticks(np.arange(0, data.shape[1]) + 0.5)
        if use_abbreviated_labels:
            xticklabels = [get_abbreviated_experience_levels([key[1]])[0] + ' -  ' + get_abbreviated_features([key[0]])[0].upper() for key in list(data.keys())]
            ax[i].set_xticklabels(xticklabels, rotation=90, fontsize=14)
        else:
            ax[i].set_xticklabels([key[1] + ' -  ' + key[0] for key in list(data.keys())], rotation=90, fontsize=14)

    fig.subplots_adjust(wspace=0.7)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'feature_matrix_unsorted')


def plot_feature_matrix_sorted(feature_matrix, cluster_meta, sort_col='cluster_id', use_abbreviated_labels=False,
                               resort_by_size=False, cmap='Blues', vmax=1, save_dir=None, folder=None, suffix=''):
    """
    plots feature matrix used for clustering sorted by sort_col

    sort_col: column in cluster_meta to sort rows of feature_matrix (cells) by
    """
    # check if there are negative values in feature_matrix, if so, use diff cmap and set vmin to -1
    if len(np.where(feature_matrix < 0)[0]) > 0:
        vmin = -1
    else:
        vmin = 0

    figsize = (15, 5)
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for i, cre_line in enumerate(get_cre_lines(cluster_meta)):
        cluster_meta_cre = cluster_meta[cluster_meta.cre_line == cre_line]
        # get cell ids for this cre line in sorted order
        if resort_by_size:
            cluster_size_order = cluster_meta_cre['cluster_id'].value_counts().index.values
            cluster_meta_cre['size_sort_cluster_id'] = [np.where(cluster_size_order == label)[0][0] for label in
                                                  cluster_meta_cre.cluster_id.values]
            sort_col = 'size_sort_cluster_id'
        sorted_cluster_meta_cre = cluster_meta_cre.sort_values(by=sort_col)
        cell_order = sorted_cluster_meta_cre.index.values
        label_values = sorted_cluster_meta_cre[sort_col].values

        # get data from feature matrix for this set of cells
        data = feature_matrix.loc[cell_order]
        ax[i] = sns.heatmap(data.values, cmap=cmap, ax=ax[i], vmin=vmin, vmax=vmax,
                            robust=True, cbar_kws={"drawedges": False, "shrink": 0.7, "label": 'coding score'})

        for x in [3, 6, 9]:
            ax[i].axvline(x=x, ymin=0, ymax=data.shape[0], color='gray', linestyle='--', linewidth=1)
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))
        ax[i].set_ylabel('cells')
        ax[i].set_ylim(0, data.shape[0])
        ax[i].set_yticks([0, data.shape[0]])
        ax[i].set_yticklabels((0, data.shape[0]), fontsize=14)
        ax[i].set_ylim(ax[i].get_ylim()[::-1])  # flip y axes so larger clusters are on top
        ax[i].set_xlabel('')
        ax[i].set_xlim(0, data.shape[1])
        ax[i].set_xticks(np.arange(0, data.shape[1]) + 0.5)
        if use_abbreviated_labels:
            xticklabels = [get_abbreviated_experience_levels([key[1]])[0] + ' -  ' + get_abbreviated_features([key[0]])[0].upper() for key in list(data.keys())]
            ax[i].set_xticklabels(xticklabels, rotation=90, fontsize=14)
        else:
            ax[i].set_xticklabels([key[1] + ' -  ' + key[0] for key in list(data.keys())], rotation=90, fontsize=14)

        # plot a line at the division point between clusters
        cluster_divisions = np.where(np.diff(label_values) == 1)[0]
        for y in cluster_divisions:
            ax[i].hlines(y, xmin=0, xmax=data.shape[1], color='k')

    fig.subplots_adjust(wspace=0.7)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'feature_matrix_sorted_by_' + sort_col + suffix)


# NOTE: the function above and below are doing the same thing and should be integrated or pruned ####

def plot_clustered_dropout_scores(df, labels=None, cmap='Blues', plot_difference=False, ax=None,):
    '''
    params:
    df: pd.DataFrame, pivoted glm output
    labels: array, clustering labels
    cmap: str, matplotlib color map to use, default= "Blues"
    plot_difference: Boolean, default=False, whether to plot dropout scores or difference
        (cluster - population) in dropout scores.
    ax: figure ax

    '''
    sort_order = np.argsort(labels)
    sorted_labels = labels[sort_order]
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 12))
    if plot_difference is True:
        df_diff = df.abs() - df.abs().mean()
        ax = sns.heatmap(df_diff.values[sort_order], cmap=cmap, ax=ax, vmin=0, vmax=1,
                         robust=True,
                         cbar_kws={"drawedges": False, "shrink": 0.8,
                                   "label": 'difference in fraction change in explained variance'})
    elif plot_difference is False:
        ax = sns.heatmap(df.abs().values[sort_order], cmap=cmap, ax=ax, vmin=0, vmax=1,
                         robust=True,
                         cbar_kws={"drawedges": False, "shrink": 0.8,
                                   "label": 'fraction change in explained variance'})
    ax.set_ylabel('cells')
    ax.set_xlabel('features')
    ax.set_title('sorted dropout scores')

    ax.set_ylim(0, df.shape[0])
    ax.set_xlim(0, df.shape[1])
    ax.set_xticks(np.arange(0.5, df.shape[1] + 0.5))
    ax.set_xticklabels([key[1] + ' - ' + key[0] for key in list(df.keys())], rotation=90)
    ax.set_xticklabels(df.keys(), rotation=90)

    ax.set_xlabel('')
    ax2 = ax.twinx()
    ax2.set_yticks([0, len(df)])
    ax2.set_yticklabels([0, len(df)])

    # plot horizontal lines to seperate the clusters
    cluster_divisions = np.where(np.diff(sorted_labels) == 1)[0]
    for y in cluster_divisions:
        ax.hlines(y, xmin=0, xmax=df.shape[1], color='k')

    # set cluster labels
    cluster_divisions = np.hstack([0, cluster_divisions, len(labels)])
    mid_cluster_divisions = []
    for i in range(0, len(cluster_divisions) - 1):
        mid_cluster_divisions.append(((cluster_divisions[i + 1] - cluster_divisions[i]) / 2) + cluster_divisions[i])

    # label cluster ids
    unique_cluster_ids = np.sort(np.unique(labels))
    ax.set_yticks(mid_cluster_divisions)
    ax.set_yticklabels(unique_cluster_ids)
    ax.set_ylabel('cluster ID')

    # separate regressors
    for x in np.arange(0, df.shape[0], 3):
        ax.vlines(x, ymin=0, ymax=df.shape[0], color='gray', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    return fig, ax


### plots for selecting #k clusters ###

def get_elbow_plots(X, n_clusters=range(2, 20), ax=None):
    '''
    Computes within cluster density and variance explained for Kmeans method.
    :param X: data
    :param n_clusters: default = range(2, 20)
    :param ax: default=None
    :return:
    '''

    km = [KMeans(n_clusters=k).fit(X) for k in n_clusters]  # get Kmeans for different Ks
    centroids = [k.cluster_centers_ for k in km]  # get centroids of clusters

    D_k = [cdist(X, cent, 'euclidean') for cent in centroids]  # compute distance of each datapoint
    # to its centroid, n clusters by n points
    dist = [np.min(D, axis=1) for D in D_k]
    avgWithinSS = [sum(d) / X.shape[0] for d in dist]

    # Total with-in sum of square
    wcss = [sum(d**2) for d in dist]
    tss = sum(pdist(X)**2) / X.shape[0]
    bss = tss - wcss

    if ax is None:
        fig, ax = plt.subplots(2, 1, figsize=(8, 12))

    # elbow curve

    ax[0].plot(n_clusters, avgWithinSS, 'k*-')
    ax[0].grid(True)
    ax[0].set_xlabel('Number of clusters')
    ax[0].set_ylabel('Average within-cluster sum of squares')
    ax[0].set_title('Elbow for KMeans clustering')

    ax[1].plot(n_clusters, bss / tss * 100, 'k*-')
    ax[1].grid(True)
    ax[1].set_xlabel('Number of clusters')
    ax[1].set_ylabel('Percentage of variance explained')
    ax[1].set_title('Elbow for KMeans clustering')

    return ax


def plot_silhouette_scores(silhouette_scores, silhouette_std, n_clusters=None,
                           save_dir=None, folder=None, ax=None, suffix=''):


    n_clusters_range = np.arange(1, len(silhouette_scores) + 1)

    if ax is None:
        figsize = (5,3)
        fig, ax = plt.subplots(figsize=figsize)

    ax.plot(n_clusters_range, silhouette_scores, 'ko-')
    if silhouette_std is not None:
        ax.errorbar(n_clusters_range, silhouette_scores, silhouette_std, color='k')
    ax.set_xlabel('Number of clusters')
    ax.set_ylabel('Silhouette score')
    if n_clusters is not None:
        ylims = ax.get_ylim()
        ax.vlines(x=n_clusters, ymin=ylims[0], ymax=ylims[1], linestyle='--', color='gray')

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'silhouette_scores' + suffix)

    return ax


def plot_silhouette_scores_n_clusters(silhouette_scores, cell_metadata, n_clusters_cre=None,
                                      save_dir=None, folder=None, suffix=''):
    """
    n_clusters_cre is a dictionary with cre lines as keys and the selected number of clusters for that cre line as values
    silhouette scores are plotted with dashed line at the x value for n_clusters_cre
    """
    figsize = (15, 3)
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for i, cre_line in enumerate(get_cre_lines(cell_metadata)):
        silhouette_scores_cre = silhouette_scores[cre_line]
        ax[i] = plot_silhouette_scores(silhouette_scores=silhouette_scores_cre[0],
                                       silhouette_std=silhouette_scores_cre[1], ax=ax[i])
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cell_metadata))
        if n_clusters_cre:
            n_clusters = n_clusters_cre[cre_line]
            ax[i].axvline(x=n_clusters, ymin=0, ymax=1, linestyle='--', color='gray')
            suffix = '_n_clusters'
        if i > 0:
            ax[i].set_ylabel('')
    plt.subplots_adjust(wspace=0.25)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'silhouette_scores' + suffix)


def plot_coclustering_matrix_and_dendrograms(coclustering_matrices, cre_line, cluster_meta, n_clusters_cre, save_dir=None, folder=None):
    """
    gets linkage matrix for coclustering matrices to create dendrogram, then plots dendrogram and coclustering heatmap accordingly
    coclustering_matrices is a dictionary where keys are cre_lines and values are dataframes of co-clustering probability for all cell pairs
    cluster_meta is a dataframe containing cluster_ids and metadata for all cells
    n_clusters_cre: dictionary with cre_lines as keys and n_clusters to use as values
    """
    from scipy.cluster.hierarchy import dendrogram, linkage
    figsize = (6, 8)
    fig, ax = plt.subplots(3, 1, figsize=figsize, gridspec_kw={'height_ratios': [1, 1, 5]})
    # get coclustering matrix and cell ID labels for this cre line
    coclustering_matrix = coclustering_matrices[cre_line]
    X = coclustering_matrix.values
    cell_specimen_ids = coclustering_matrix.index.values
    labels = cluster_meta.loc[cell_specimen_ids].cluster_id.values
    # get linkage matrix using same parameters as were used for clustering
    Z = linkage(X, method='average', metric='euclidean')
    # create dendrogram from linkage matrix and get dict R to get the leaves
    R = dendrogram(Z, no_plot=True,)  # truncate_mode='level', p=p)
    # the leaves are the original matrix indices reordered according to dendrogram
    leaves = R['leaves']
    print('n_leaves:', len(leaves))

    # reorder the labels corresponding to rows (cell_specimen_id) of coclustering matrix by the leaf order
    leaf_cluster_ids = labels[leaves]  # labels=leaf_cluster_ids,
    # get the unique cluster IDs in the same order as they occur in the leaves of dendrogram
    cluster_order = list(dict.fromkeys(leaf_cluster_ids))
    cluster_order = [int(c) for c in cluster_order]
    # define a leaf label function for what to do when labeling non-singleton clusters

    def llf(xx):
        print(xx)
        return str(cluster_order[xx])
    # now plot the same dendrogram with labels
    dendrogram(Z, labels=leaf_cluster_ids, ax=ax[1])  # truncate_mode='level', p=p,
    ax[1].grid(False)
    ax[1].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))

    # plot dendrogram with leaves truncated to highest level nodes (p=n_clusters)
    dendrogram(Z, truncate_mode='lastp', p=n_clusters_cre[cre_line], color_threshold=0, ax=ax[0])  # leaf_label_func=llf,truncate_mode='level', p=p,
    # put the order of cluster_ids in the dendrogram in the title
    title = 'cluster order: '
    for c in cluster_order:
        title = title + str(int(c)) + ','
    ax[0].set_title(title)
    print(cluster_order)
    ax[0].grid(False)

    # Sort co-clustering matrix according to dendrogram output and plot
    # reorder cell_specimen_ids (corresponding to rows and cols of coclustering matrix) by the leaf order in the dendrogram
    sorted_cell_specimen_ids = cell_specimen_ids[leaves]
    # sort rows and cols of coclustering matrix by sorted cell_specimen_ids
    sorted_coclustering_matrix = coclustering_matrix.loc[sorted_cell_specimen_ids]
    sorted_coclustering_matrix = sorted_coclustering_matrix[sorted_cell_specimen_ids]
    ax[2] = sns.heatmap(sorted_coclustering_matrix, cmap="Greys", ax=ax[2], square=True,
                        cbar=True, cbar_kws={"drawedges": False, "label": 'probability of co-clustering'},)
    ax[2].set_xticklabels('')
    ax[2].set_yticks((0, sorted_coclustering_matrix.shape[0]))
    ax[2].set_yticklabels((0, sorted_coclustering_matrix.shape[0]))
    ax[2].set_ylabel('cells')
    plt.subplots_adjust(hspace=0.5)
    if save_dir:
        filename = 'coclustering_matrix_sorted_by_dendrogram_' + cre_line.split('-')[0]
        utils.save_figure(fig, figsize, save_dir, folder, filename, formats=['.png'])  # saving to PDF is super slow


def plot_coclustering_matrix_sorted_by_cluster_size(coclustering_matrices, cluster_meta, cre_line,
                                                    save_dir=None, folder=None, suffix='', ax=None):
    """
    plot co-clustering matrix sorted by cluster size for a given cre_line
    will save plot if save_dir and folder are provided (and ax is None)
    if ax is provided, will plot on provided ax
    """
    coclustering_matrix = coclustering_matrices[cre_line]
    if cre_line != 'all':
        cre_meta = cluster_meta[cluster_meta.cre_line == cre_line]
    elif cre_line == 'all': 
        cre_meta = cluster_meta.copy()
    cre_meta = cre_meta.sort_values(by='cluster_id')
    sorted_cell_specimen_ids = cre_meta.index.values
    # sort rows and cols of coclustering matrix by sorted cell_specimen_ids
    sorted_coclustering_matrix = coclustering_matrix.loc[sorted_cell_specimen_ids]
    sorted_coclustering_matrix = sorted_coclustering_matrix[sorted_cell_specimen_ids]

    if ax is None:
        figsize = (8, 8)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.heatmap(sorted_coclustering_matrix, cmap="Greys", ax=ax, square=True,
                     cbar=True, cbar_kws={"drawedges": False, "label": 'probability of\nco-clustering', 'shrink': 0.7, },)
    if cre_line == 'all':
        ax.set_title('all cell types clustered')
    else:
        ax.set_title(processing.get_cre_line_map(cre_line))
    ax.set_yticks((0, sorted_coclustering_matrix.shape[0]))
    ax.set_yticklabels((0, sorted_coclustering_matrix.shape[0]), fontsize=20)
    ax.set_ylabel('cells', fontsize=20)
    ax.set_xticks((0, sorted_coclustering_matrix.shape[0]))
    ax.set_xticklabels((0, sorted_coclustering_matrix.shape[0]), fontsize=20, rotation=0)
    ax.set_xlabel('')
    sns.despine(ax=ax, bottom=False, top=False, left=False, right=False)
    if save_dir:
        filename = 'coclustering_matrix_sorted_by_cluster_size_' + cre_line.split('-')[0]+suffix
        utils.save_figure(fig, figsize, save_dir, folder, filename)  # saving to PDF is super slow
    return ax


def plot_affinity_matrix(feature_matrix, cluster_meta, cre_line, n_clusters_cre, save_dir=None, folder=None, ax=None):
    """
    plot affinity matrix from spectral clustering of dropout scores
    """

    from sklearn.cluster import SpectralClustering

    sc = SpectralClustering()

    n_clusters = n_clusters_cre[cre_line]
    cell_specimen_ids = cluster_meta[cluster_meta.cre_line == cre_line].index.unique()
    X = feature_matrix.loc[cell_specimen_ids].copy()

    sc.n_clusters = n_clusters
    x = sc.fit(X.values)

    sort_order = np.argsort(x.labels_)
    affinity = pd.DataFrame(x.affinity_matrix_)
    affinity = affinity.loc[sort_order]
    affinity = affinity[sort_order]
    figsize = (5, 5)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.heatmap(affinity, square=True, cmap='Greys', vmin=0, vmax=1, cbar_kws={'label': 'similarity', 'shrink': 0.7}, ax=ax)
    ax.set_xticks((0, len(affinity)))
    ax.set_xticklabels([])
    ax.set_yticks((0, len(affinity)))
    ax.set_yticklabels((0, len(affinity)))
    ax.set_ylabel('cells')
    ax.set_title(processing.get_cell_type_for_cre_line(cre_line, cluster_meta) + '\naffinity matrix')

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'affinity_matrix_' + cre_line)
    return ax


def plot_umap_for_clusters(cluster_meta, feature_matrix, umap_df=None, label_col='cluster_id', cre_lines = ['all'], save_dir=None, folder=None):
    """
    plots umap for each cre line, colorized by metadata column provided as label_col

    label_col: column in cluster_meta to colorize points by
    """

    import umap

    # make sure feature matrix contains same cells as cluster_meta
    csids = cluster_meta.index.values
    feature_matrix = feature_matrix.loc[csids]

    if cre_lines is None:
        cre_lines = get_cre_lines(cluster_meta)
    
    figsize = (3*len(cre_lines), 3)

    fig, axes = plt.subplots(1, len(cre_lines), figsize=figsize, sharex=True, sharey=True)
    plt.subplots_adjust(wspace=0.7)
    for i, cre_line in enumerate(cre_lines):
        # get feature matrix for this cre line
        feature_matrix_cre = processing.get_feature_matrix_for_cre_line(feature_matrix, cluster_meta, cre_line)
        cluster_meta_cre = cluster_meta.loc[feature_matrix_cre.index.values]
        if cre_line != 'all':
            umap_df = processing.get_umap_results(feature_matrix_cre, cluster_meta_cre, save_dir, suffix=cre_line)
        else:
            if umap_df is None:
                print('running umap for all cre')
                # if no umap_df is provided, run it
                umap_df = processing.get_umap_results(feature_matrix_cre, cluster_meta_cre, save_dir, suffix=cre_line)
            else:
                print('using provided umap_df')
        # get number of unique values in label_col to color by
        n_cols = len(cluster_meta_cre[label_col].unique())
        palette = sns.color_palette('hls', n_cols)
        # label points
        cre_csids = cluster_meta_cre.index.values
        labels = [cluster_meta_cre.loc[cell_specimen_id][label_col] for cell_specimen_id in cre_csids]
        umap_df['labels'] = labels
        if cre_line == 'all':
            ax=axes
        else:
            ax=axes[i]
        ax = sns.scatterplot(data=umap_df, x='x', y='y', hue='labels', s=6, ax=ax, palette=palette)
        ax.set_xlabel('UMAP 1')
        ax.set_ylabel('UMAP 2')
        ax.legend(fontsize='xx-small', title=label_col, title_fontsize='xx-small', bbox_to_anchor=(1, 1))
        ax.set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))


    plt.subplots_adjust(wspace=0.3)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'UMAP_' + label_col)


def plot_umap_for_clusters_separately(cluster_meta, feature_matrix, umap_df=None, label_col='cluster_id', save_dir=None, folder=None):
    """
    plots umap for each cre line, colorized by metadata column provided as label_col

    label_col: column in cluster_meta to colorize points by
    """

    import umap

    csids = cluster_meta.index.values
    feature_matrix = feature_matrix.loc[csids]

    cluster_ids = np.sort(cluster_meta.cluster_id.unique())
    csids = cluster_meta.index.values

    if umap_df is None:
        X = feature_matrix.values
        fit = umap.UMAP()
        u = fit.fit_transform(X)
        umap_df = pd.DataFrame()
        umap_df['x'] = u[:, 0]
        umap_df['y'] = u[:, 1]

    figsize = (12, 9)
    fig, ax = plt.subplots(3, 4, figsize=figsize, sharex=True, sharey=True)
    ax = ax.ravel()
    for i, cluster_id in enumerate(cluster_ids):
        # get number of unique values in label_col to color by
        this_cluster_meta = cluster_meta[cluster_meta.cluster_id == cluster_id]

        # labels = np.zeros(len(cluster_meta))
        labels = [1 if cluster_meta.loc[cell_specimen_id, 'cluster_id'] == cluster_id else 0 for cell_specimen_id in csids]
        color2 = sns.color_palette('hls', len(cluster_ids))[i]
        palette = [[0.8, 0.8, 0.8], color2]
        umap_df['labels'] = labels
        ax[i] = sns.scatterplot(data=umap_df, x='x', y='y', hue='labels', s=4, ax=ax[i], palette=palette)
        ax[i].set_xlabel('UMAP 1')
        ax[i].set_ylabel('UMAP 2')
        ax[i].set_title('cluster ' + str(cluster_id))
        ax[i].get_legend().remove()
        i += 1
    # ax[i-1].legend(fontsize='x-small', title=label_col, title_fontsize='x-small', bbox_to_anchor=(1, 1))

    plt.subplots_adjust(hspace=0.3)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'UMAP_per_cluster')


def plot_umap_for_features_separately(cluster_meta, feature_matrix, umap_df=None, label_col='cluster_id', cmap='hls', save_dir=None, folder=None):
    """
    plots umap for each cre line, colorized by metadata column provided as label_col

    label_col: column in cluster_meta to colorize points by
    umap_df: saved umap results saved as dataframe with x and y as cols for umap dim 0 and 1
    """

    import umap

    # make sure feature matrix has same cells as cluster_meta
    feature_matrix = feature_matrix.loc[cluster_meta.index.values]

    axes_labels = np.sort(cluster_meta[label_col].unique())
    n_axes = len(axes_labels)
    csids = cluster_meta.index.values

    if umap_df is None:
        X = feature_matrix.values
        fit = umap.UMAP()
        u = fit.fit_transform(X)
        umap_df = pd.DataFrame()
        umap_df['x'] = u[:, 0]
        umap_df['y'] = u[:, 1]

    figsize = (3 * n_axes, 2.75)
    fig, ax = plt.subplots(1, n_axes, figsize=figsize, sharex=True, sharey=True)
    for i, axes_label in enumerate(axes_labels):
        # plot all points in gray
        umap_df['labels'] = np.ones(len(csids))
        ax[i] = sns.scatterplot(data=umap_df, x='x', y='y', s=4, ax=ax[i], color=[0.8, 0.8, 0.8], zorder=0)

        # plot relevant points in color
        labels = [1 if cluster_meta.loc[cell_specimen_id, label_col] == axes_label else np.nan for cell_specimen_id in csids]
        # color2 = sns.color_palette(cmap, len(axes_labels))[i]
        palette = [cmap[i]]
        umap_df['labels'] = labels
        ax[i] = sns.scatterplot(data=umap_df, x='x', y='y', hue='labels', s=4, ax=ax[i], palette=palette, zorder=1000000)
        ax[i].set_xlabel('UMAP 1')
        ax[i].set_ylabel('UMAP 2')
        ax[i].set_title(axes_label)
        ax[i].get_legend().remove()
        i += 1
    # ax[i-1].legend(fontsize='x-small', title=label_col, title_fontsize='x-small', bbox_to_anchor=(1, 1))

    # plt.subplots_adjust(hspace=0.3, wspace=0.3)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'UMAP_per_' + label_col)


def plot_umap_with_labels(X, labels, ax=None, filename_string=''):
    fit = umap.UMAP()
    u = fit.fit_transform(X)
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.scatter(u[:, 0], u[:, 1], c=labels)
    plt.tight_layout()
    ax.set_title(filename_string)
    return ax


def plot_cluster_density(df_dropouts=None, labels_list=None, cluster_corrs=None, ax=None):
    if cluster_corrs is None:
        cluster_corrs = get_cluster_density(df_dropouts, labels_list)
    df_labels = pd.DataFrame(columns=['corr', 'labels'])
    for key in cluster_corrs.keys():
        data = np.array([cluster_corrs[key], np.repeat(key, len(cluster_corrs[key]))])
        tmp = pd.DataFrame(data.transpose(), columns=['corr', 'labels'])
        df_labels = df_labels.append(tmp, ignore_index=True)
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(max(cluster_corrs.keys()), 6))
    ax.axhline(xmin=-1, xmax=max(cluster_corrs.keys()) + 1, color='grey')
    # sns.violinplot(data=df_labels, x='labels', y='corr', ax=ax)
    sns.boxplot(data=df_labels, x='labels', y='corr', ax=ax)
    return ax


def plot_within_cluster_correlations(cluster_meta, sort_order=None, spearman=False, suffix='_cluster_id_sort',
                                                  save_dir=None, folder=None, ax=None):
    """
    plot distribution of within cluster correlations for each cluster_id in cluster_meta
    cluster_meta must include one of these columns: 'within_cluster_correlation', 'within_cluster_correlation_s', 'within_cluster_correlation_p'
    if spearman=False, will load pearson corr values, else spearman
    if the relevant column in cluster_meta is 'within_cluster_correlation', it is unknown whether spearman or pearson was used, but the correlation values will still be plotted

    sort_order: can be 'cluster_id' or 'manual_sort_order'
    """

    # get feature_matrix for this cre line
    cluster_ids = np.sort(cluster_meta.cluster_id.unique())
    n_clusters = len(cluster_ids)
    # create fig proportional to number clusters
    if ax is None:
        figsize = (0.5 * n_clusters, 3)
        fig, ax = plt.subplots(figsize=figsize)
    # get xaxis orrder based on provided sort_order
    if sort_order is None:
        order = cluster_ids
    else:
        order = sort_order
    if spearman:
        suffix = suffix+'_spearman'
        ylabel = 'Spearman\ncorrelation'
    elif not spearman:
        suffix = suffix + '_pearson'
        ylabel = 'Pearson\ncorrelation'

    # violin or boxplot of cluster correlation values
    ax = sns.boxplot(data=cluster_meta, x='cluster_id', y='within_cluster_correlation',
                     order=order, ax=ax, color='white', width=0.5)
    # add line at 0
    ax.axhline(y=0, xmin=0, xmax=1, color='grey', linestyle='--')
    ax.set_title('Within cluster correlation')
    ax.set_xticklabels(np.arange(1, n_clusters+1))
    ax.set_ylabel(ylabel)
    ax.set_xlabel('Cluster ID')
    ax.set_ylim(-0.5, 1.1)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'within_cluster_correlations' + suffix)
    return ax


def plot_within_cluster_correlations_all_cre(cluster_meta, n_clusters_cre, sort_order=None, spearman=False, suffix='_cluster_id_sort', save_dir=None, folder=None):
    """
    plot distribution of within cluster correlations for all cre lines, sorted by sort_order

    cluster_meta must include one of these columns: 'within_cluster_correlation', 'within_cluster_correlation_s', 'within_cluster_correlation_p'
    if spearman=False, will load pearson corr values, else spearman
    if the relevant column in cluster_meta is 'within_cluster_correlation', it is unknown whether spearman or pearson was used, but the correlation values will still be plotted


    sort_order: dict with cre_lines as keys, order of cluster to sort by as values
    """
    cre_lines = get_cre_lines(cluster_meta)
    n_clusters = [n_clusters_cre[cre] for cre in cre_lines]

    figsize = (12, 2.5)
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw={'width_ratios': n_clusters})
    for i, cre_line in enumerate(cre_lines):
        cluster_meta_cre = cluster_meta[cluster_meta.cre_line==cre_line]
        ax[i] = plot_within_cluster_correlations(cluster_meta_cre, sort_order=sort_order, spearman=spearman, ax=ax[i])
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))
        if i > 0:
            ax[i].set_ylabel('')

    plt.subplots_adjust(wspace=0.3)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'within_cluster_correlations_' + suffix)


### clustering results plotting functions ###

def plot_dropout_heatmap(cluster_meta, feature_matrix, cluster_id, cre_line=None, cbar=False,
                         abbreviate_features=False, abbreviate_experience=False,
                         cluster_size_in_title=True, small_fontsize=False, ax=None):
    """
    Plots the average dropout score heatmap for a given cluster
    If cre_line is not None, will filter by cre line before computing average cluster dropout scores
    if cluster_size_in_title is True, title will include the fraction of cells in that cluster relative to the full population
    (full population is all cells in cluster_meta if cre_line is None, else full population will be all cells in that cre line)

    cluster_meta: dataframe with cell_specimen_id as index, cluster_id, cre_line and other metadata as columns
    feature_matrix: input to clustering - dataframe of dropout scores for features x experience levels,
                    index must be cell_specimen_id
    cre_line: string, name of cre line this cluster is in
    cluster_id: cluster ID within cre line; must be cluster_id corresponding to cluster size
    """
    # check if there are negative values in feature_matrix, if so, use diff cmap and set vmin to -1
    if len(np.where(feature_matrix < 0)[0]) > 0:
        vmin = -1
        cmap = 'RdBu'
    else:
        vmin = 0
        cmap = 'Blues'
    if cre_line is not None:
        all_csids = cluster_meta[(cluster_meta['cre_line'] == cre_line)].index.values
        this_cluster_meta = cluster_meta[(cluster_meta['cluster_id'] == cluster_id) &
                                         (cluster_meta['cre_line'] == cre_line)]
        this_cluster_csids = this_cluster_meta.index.values
        feature_matrix = processing.get_feature_matrix_for_cre_line(feature_matrix, cluster_meta, cre_line)
    else:
        all_csids = cluster_meta.index.values
        this_cluster_meta = cluster_meta[(cluster_meta['cluster_id'] == cluster_id)]
        this_cluster_csids = this_cluster_meta.index.values

    mean_dropout_df = feature_matrix.loc[this_cluster_csids].mean().unstack()
    print(mean_dropout_df)
    if 'all-images' in mean_dropout_df.index.values: 
        features = processing.get_features_for_clustering()
    else:
        features = processing.get_feature_labels_for_clustering()
    mean_dropout_df = mean_dropout_df.loc[features]  # order regressors in a specific order
    print(mean_dropout_df)

    if ax is None:
        fig, ax = plt.subplots(figsize=(2.5,2))
    ax = sns.heatmap(mean_dropout_df, cmap=cmap, vmin=vmin, vmax=1, ax=ax, cbar=cbar, cbar_kws={'label': 'coding score'})
    if cluster_size_in_title:
        # fraction is number of cells in this cluster vs all cells in this cre line
        fraction_cre = len(this_cluster_csids) / float(len(all_csids))
        fraction = np.round(fraction_cre * 100, 1)
        # set title and labels
        ax.set_title('cluster ' + str(cluster_id) + '\n' + str(fraction) + '%, n=' + str(len(this_cluster_csids)))
    else:
        if cre_line is not None:
            # title is cre line abbreviation and cluster #
            cell_type = processing.get_cell_type_for_cre_line(cre_line, cluster_meta)
            cell_type_abbreviation = cell_type[:3]
            ax.set_title(cell_type_abbreviation + ' cluster ' + str(cluster_id))
        else:
            ax.set_title(' cluster ' + str(cluster_id))
    ax.set_yticks(np.arange(0.5, len(mean_dropout_df.index.values) + 0.5))
    if abbreviate_features:
        # set yticks to abbreviated feature labels
        feature_abbreviations = get_abbreviated_features(mean_dropout_df.index.values)
        ax.set_yticklabels(feature_abbreviations, rotation=0)
    else:
        ax.set_yticklabels(mean_dropout_df.index.values, rotation=0, fontsize=14)
    if abbreviate_experience:
        # set xticks to abbreviated experience level labels
        exp_level_abbreviations = get_abbreviated_experience_levels(mean_dropout_df.columns.values)
        ax.set_xticklabels(exp_level_abbreviations, rotation=90)
    else:
        ax.set_xticklabels(mean_dropout_df.columns.values, rotation=90, fontsize=14)
    ax.set_ylim(0, mean_dropout_df.shape[0])
    # invert y axis so images is always on top
    ax.invert_yaxis()
    ax.set_xlabel('')
    if small_fontsize:
        ax = standardize_axes_fontsize(ax)
    return ax


def plot_dropout_heatmaps_and_save_to_cell_examples_folders(cluster_meta, feature_matrix, save_dir):
    """
    loops through each cluster in each cre line and saves average dropout heatmap to the matched_cell_examples folder
    within matched_cell_examples, creates a folder for each cre line and each cluster ID and saves plot there
    """
    cre_lines = get_cre_lines(cluster_meta)
    for cre_line in cre_lines:
        clusters = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
        for i, cluster_id in enumerate(clusters):
            # plot each cluster separately
            figsize = (3, 2.5)
            fig, ax = plt.subplots(figsize=figsize)
            ax = plot_dropout_heatmap(cluster_meta, feature_matrix, cluster_id, cre_line, ax=ax)
            # save in same folder as matched cell examples for this cre line and cluster ID
            plot_save_dir = os.path.join(save_dir, 'matched_cell_examples', cre_line)
            if not os.path.exists(plot_save_dir):
                os.mkdir(plot_save_dir)
            folder = 'cluster_' + str(int(cluster_id))
            filename = 'average_cluster_heatmap_' + cre_line.split('-')[0] + '_cluster_' + str(cluster_id)
            utils.save_figure(fig, figsize, plot_save_dir, folder, filename)


def plot_dropout_heatmaps_for_clusters(cluster_meta, feature_matrix, sort_col='cluster_id', save_dir=None, folder=None):
    """
    Plot average dropout score heatmap for each cluster in each cre_line
    Plot format is 6 rows x 1-3 columns depending on how many clusters there are

    sort_col: column in cluster_meta to sort clusters by for plotting
                can be 'labels', 'cluster_id', or 'manual_sort_order'
    """

    for cre_line in get_cre_lines(cluster_meta):

        # plot clusters in order of sort_col
        clusters = np.sort(cluster_meta[cluster_meta.cre_line == cre_line][sort_col].unique())
        n_clusters = len(clusters)

        if n_clusters <= 6:
            figsize = (1.75, 14)
            fig, ax = plt.subplots(6, 1, figsize=figsize, sharex=True, sharey=True)
        elif n_clusters <= 12:
            figsize = (4, 14)
            fig, ax = plt.subplots(6, 2, figsize=figsize, sharex=True, sharey=True)
        elif n_clusters <= 18:
            figsize = (5.5, 14)
            fig, ax = plt.subplots(6, 3, figsize=figsize, sharex=True, sharey=True)
        else:
            print('too many clusters to plot, adapt plotting code if needed')
        ax = ax.ravel()

        # loop through clusters in sorted order
        for i, cluster_id in enumerate(clusters):
            # # generate and label plot for original cluster_id
            # original_cluster_id = cluster_meta[(cluster_meta.cre_line == cre_line) & (
            #     cluster_meta[sort_col] == cluster_id)].original_cluster_id.unique()[0]
            ax[i] = plot_dropout_heatmap(cluster_meta, feature_matrix, cluster_id, cre_line, ax=ax[i])

        plt.suptitle(get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.51, y=.95, fontsize=16)
        plt.subplots_adjust(hspace=0.6, wspace=0.4)
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder,
                              'cluster_heatmaps_' + sort_col + '_' + cre_line.split('-')[0])


def plot_average_dropout_heatmap_for_cre_lines(dropouts, cluster_meta, save_dir=None, folder=None, suffix='', suptitle=None):
    """
    plot average dropout score for each cre line
    """
    dropouts_meta = dropouts.merge(cluster_meta[['cre_line', 'binned_depth', 'targeted_structure']], on='cell_specimen_id')

    figsize = (15, 2)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=False)
    ax = ax.ravel()
    for i, cre_line in enumerate(get_cre_lines(cluster_meta)):
        mean_dropouts = dropouts_meta[dropouts_meta.cre_line == cre_line].groupby('experience_level').mean()[processing.get_features_for_clustering()]
        ax[i] = sns.heatmap(mean_dropouts.T, cmap='Blues', vmin=0, vmax=0.5, ax=ax[i], cbar_kws={'shrink': 0.7, 'label': 'coding score'})
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))
        ax[i].set_ylim(0, 4)
        ax[i].set_ylim(0, 4)
        ax[i].set_xlabel('')
        ax[i].invert_yaxis()
    plt.subplots_adjust(wspace=1.2)
    if suptitle is not None:
        plt.suptitle(suptitle, x=0.5, y=1.3)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'average_dropout_heatmaps' + suffix)


def plot_std_dropout_heatmap_for_cre_lines(dropouts, cluster_meta, save_dir=None, folder=None):
    """
    plot average dropout score for each cre line
    """
    dropouts_meta = dropouts.merge(cluster_meta[['cre_line', 'binned_depth', 'targeted_structure']], on='cell_specimen_id')

    figsize = (15, 2)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=False)
    ax = ax.ravel()
    for i, cre_line in enumerate(get_cre_lines(cluster_meta)):
        mean_dropouts = dropouts_meta[dropouts_meta.cre_line == cre_line].groupby('experience_level').var()[processing.get_features_for_clustering()]
        ax[i] = sns.heatmap(mean_dropouts.T, cmap='Purples', vmin=0, vmax=0.25, ax=ax[i], cbar_kws={'shrink': 0.7, 'label': 'standard\ndeviation'})
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))
        ax[i].set_ylim(0, 4)
        ax[i].set_xlabel('')
        ax[i].invert_yaxis()
    plt.subplots_adjust(wspace=1.2)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'standard_deviation_dropout_heatmaps')


def plot_clusters(dropout_df, cluster_meta=None, plot_difference=False, mean_response_df=None, save_plots=False, path=None):
    '''
    Plots heatmaps and descriptors of clusters.
    dropout_df: dataframe of dropout scores, n cells by n regressors by experience level
    cluster_meta: df with cluster id and cell specimen id columns
    plot_difference: Boolean to plot difference (cluster - population) of mean dropout scores on the heatmap
    mean_response_df: dataframe with mean responseswith cell specimen id, timestamps, and mean_response columns

    :return:
    '''

    # Set up the variables

    cluster_ids = cluster_meta['cluster_id'].value_counts().index.values  # sort cluster ids by size
    n_clusters = len(cluster_ids)
    palette = utils.get_cre_line_colors()
    palette_exp = utils.get_experience_level_colors()
    depths = [75, 175, 275, 375]
    areas = ['VISp', 'VISl']

    # get number of animals per cluster
    # grouped_df = cluster_meta.groupby('cluster_id')
    # N_mice = grouped_df.agg({"mouse_id": "nunique"})

    # Set up figure
    fig, ax = plt.subplots(5, n_clusters, figsize=(n_clusters * 2, 14),
                           sharex='row',
                           sharey='row',
                           gridspec_kw={'height_ratios': [3, 2, 2, 1, 2]},
                           )
    ax = ax.ravel()
    for i, cluster_id in enumerate(cluster_ids):

        # 1. Mean dropout scores
        this_cluster_ids = cluster_meta[cluster_meta['cluster_id'] == cluster_id]['cell_specimen_id'].unique()
        mean_dropout_df = dropout_df.loc[this_cluster_ids].mean().unstack()
        if plot_difference is False:
            ax[i] = sns.heatmap(mean_dropout_df,
                                cmap='RdBu',
                                vmin=-1,
                                vmax=1,
                                ax=ax[i],
                                cbar=False, )
        elif plot_difference is True:
            mean_dropout_df_diff = mean_dropout_df.abs() - dropout_df.mean().unstack().abs()
            ax[i] = sns.heatmap(mean_dropout_df_diff,
                                cmap='RdBu',
                                vmin=-1,
                                vmax=1,
                                ax=ax[i],
                                cbar=False, )

        # 2. By cre line
        # % of total cells in this cluster
        within_cluster_meta = \
            cluster_meta[cluster_meta['cluster_id'] == cluster_id].drop_duplicates('cell_specimen_id').groupby(
                'cell_type').count()[['cluster_id']]
        n_cells = within_cluster_meta.sum().values[0]
        all_df = cluster_meta.drop_duplicates('cell_specimen_id').groupby('cell_type').count()[['cluster_id']]
        fraction_cre = within_cluster_meta / all_df
        fraction_cre.sort_index(inplace=True)
        # add numerical column for sns.barplot
        fraction_cre['cell_type_index'] = np.arange(0, fraction_cre.shape[0])
        fraction = np.round(fraction_cre[['cluster_id']].values * 100, 1)

        ax[i + len(cluster_ids)] = sns.barplot(data=fraction_cre,
                                               y='cluster_id',
                                               x='cell_type_index',
                                               palette=palette,
                                               ax=ax[i + len(cluster_ids)])
        if fraction_cre.shape[0] == 3:
            ax[i + len(cluster_ids)].set_xticklabels(['Exc', 'SST', 'VIP'], rotation=90)
        # else:
        #    ax[i + len(cluster_ids)].set_xticklabels(fraction_cre.index.values, rotation=90)
        ax[i + len(cluster_ids)].set_ylabel('fraction cells\nper class')
        ax[i + len(cluster_ids)].set_xlabel('')
        # ax[i+ len(cluster_ids)].set_title('n mice = ' + str(N_mice.loc[cluster_id].values), fontsize=16)

        # set title and labels
        ax[i].set_title('cluster ' + str(i) + '\n' + str(fraction[0][0]) + '%, n=' + str(n_cells), fontsize=16)
        ax[i].set_yticklabels(mean_dropout_df.index.values, rotation=0)
        ax[i].set_ylim(-0.5, 4.5)
        ax[i].set_xlabel('')

        # 3. Plot by depth
        within_cluster_meta = \
            cluster_meta[cluster_meta['cluster_id'] == cluster_id].drop_duplicates('cell_specimen_id').groupby(
                'binned_depth').count()[['cluster_id']]
        all_df = cluster_meta.drop_duplicates('cell_specimen_id').groupby('binned_depth').count()[['cluster_id']]
        fraction_depth = within_cluster_meta / all_df
        fraction_depth.reset_index(inplace=True)
        ax[i + (len(cluster_ids) * 2)] = sns.barplot(data=fraction_depth,
                                                     x='binned_depth',
                                                     y='cluster_id',
                                                     order=depths,
                                                     palette='gray',
                                                     ax=ax[i + (len(cluster_ids) * 2)])
        # set labels
        ax[i + (len(cluster_ids) * 2)].set_xlabel('depth (um)')
        ax[i + (len(cluster_ids) * 2)].set_ylabel('fraction cells\nper depth')
        ax[i + (len(cluster_ids) * 2)].set_xticks(np.arange(0, len(depths)))
        ax[i + (len(cluster_ids) * 2)].set_xticklabels(depths, rotation=90)

        # 4. Plot by area
        within_cluster_meta = \
            cluster_meta[cluster_meta['cluster_id'] == cluster_id].drop_duplicates('cell_specimen_id').groupby(
                'targeted_structure').count()[['cluster_id']]
        all_df = cluster_meta.drop_duplicates('cell_specimen_id').groupby('targeted_structure').count()[['cluster_id']]
        fraction_area = within_cluster_meta / all_df
        fraction_area.reset_index(inplace=True, drop=False)

        ax[i + (len(cluster_ids) * 3)] = sns.barplot(data=fraction_area,
                                                     # orient='h',
                                                     x='targeted_structure',
                                                     y='cluster_id',
                                                     order=areas,
                                                     palette='gray',
                                                     ax=ax[i + (len(cluster_ids) * 3)])
        # set labels
        ax[i + (len(cluster_ids) * 3)].set_xlabel('area')
        ax[i + (len(cluster_ids) * 3)].set_ylabel('fraction cells\nper area')
        ax[i + (len(cluster_ids) * 3)].set_xticklabels(areas, rotation=0)

        # plot mean traces

        # axes_column = 'cluster_id'
        hue_column = 'experience_level'
        hue_conditions = np.sort(cluster_meta[hue_column].unique())
        timestamps = cluster_meta['trace_timestamps'][0]
        xlim_seconds = [-1, 1.5]
        change = False
        omitted = True
        xlabel = 'Time (sec)'

        for c, hue in enumerate(hue_conditions):

            traces = cluster_meta[(cluster_meta['cluster_id'] == cluster_id) &
                                (cluster_meta[hue_column] == hue)].mean_trace.values
            for t in range(0, np.shape(traces)[0]):
                traces[t] = signal.resample(traces[t], len(timestamps))
            ax[i + (len(cluster_ids) * 4)] = utils.plot_mean_trace(np.asarray(traces),
                                                                   timestamps, ylabel='response',
                                                                   legend_label=hue,
                                                                   color=palette_exp[c],
                                                                   interval_sec=1,
                                                                   plot_sem=False,
                                                                   xlim_seconds=xlim_seconds,
                                                                   ax=ax[i + (len(cluster_ids) * 4)])
            ax[i + (len(cluster_ids) * 4)] = utils.plot_flashes_on_trace(ax[i + (len(cluster_ids) * 4)], timestamps,
                                                                         change=change, omitted=omitted)
            ax[i + (len(cluster_ids) * 4)].axvline(x=0, ymin=0, ymax=1, linestyle='--', color='gray')
            ax[i + (len(cluster_ids) * 4)].set_title('')
            ax[i + (len(cluster_ids) * 4)].set_xlim(xlim_seconds)
            ax[i + (len(cluster_ids) * 4)].set_xlabel(xlabel)

        if i != 0:
            ax[i + len(cluster_ids)].set_ylabel('')
            ax[i + (len(cluster_ids) * 2)].set_ylabel('')
            ax[i + (len(cluster_ids) * 3)].set_ylabel('')
            ax[i + (len(cluster_ids) * 4)].set_ylabel('')
    return fig
    plt.tight_layout()


def plot_clusters_columns_all_cre_lines(df, df_meta, labels_cre, multi_session_df, save_dir=None):
    """
    plots dropout scores per cluster, per cre line, in a compact format
    df: reshaped dataframe of dropout scores for matched cells
    df_meta: metadata for each cell in df
    labels_cre: dict of cluster labels for each cre line
    multi_session_df: dataframe with trial averaged traces to plot per cluster
    """
    cells_table = loading.get_cell_table()
    cre_lines = np.sort(df_meta.cre_line.unique())[::-1]

    for cre_line in cre_lines:
        cell_type = df_meta[df_meta.cre_line == cre_line].cell_type.unique()[0]

        print(cre_line, cell_type)
        cids = df_meta[df_meta['cre_line'] == cre_line]['cell_specimen_id']
        df_sel = df.loc[cids]
        labels = labels_cre[cre_line]
        cluster_meta = pd.DataFrame(index=df_sel.index, columns=['cluster_id'], data=labels)
        cluster_meta = cluster_meta.merge(cells_table[['cell_specimen_id', 'cell_type', 'cre_line', 'experience_level',
                                                   'binned_depth', 'targeted_structure']], on='cell_specimen_id')
        cluster_meta = cluster_meta.drop_duplicates(subset='cell_specimen_id')
        cluster_meta.reset_index(inplace=True)

        dropout_df = df_sel.copy()

        cluster_mdf = multi_session_df.merge(cluster_meta[['cell_specimen_id', 'cluster_id']],
                                             on='cell_specimen_id',
                                             how='inner')

        # Set up the variables

        # cluster_ids = cluster_meta['cluster_id'].value_counts().index.values  # sort cluster ids by size
        cluster_ids = cluster_meta.groupby(['cluster_id']).count()[['cell_specimen_id']].sort_values(by='cell_specimen_id').index.values
        n_clusters = len(cluster_ids)
        # palette = utils.get_cre_line_colors()
        palette_exp = utils.get_experience_level_colors()
        depths = [75, 175, 275, 375]
        areas = ['VISp', 'VISl']

        # get number of animals per cluster
        # grouped_df = cluster_meta.groupby('cluster_id')
        # N_mice = grouped_df.agg({"mouse_id": "nunique"})

        # Set up figure
        n_cols = 4
        figsize = (12, n_clusters * 2,)
        fig, ax = plt.subplots(n_clusters, n_cols, figsize=figsize, sharex='col', gridspec_kw={'width_ratios': [2, 3, 2, 1.25]})
        ax = ax.ravel()
        for i, cluster_id in enumerate(cluster_ids[::-1]):

            # % of total cells in this cluster
            within_cluster_meta = cluster_meta[cluster_meta['cluster_id'] == cluster_id].drop_duplicates('cell_specimen_id').groupby(
                'cell_type').count()[['cluster_id']]
            all_df = cluster_meta.drop_duplicates('cell_specimen_id').groupby('cell_type').count()[['cluster_id']]
            n_cells = within_cluster_meta.cluster_id.values[0]
            fraction = within_cluster_meta / all_df
            fraction = np.round(fraction.cluster_id.values[0] * 100, 1)

            # 1. Mean dropout scores
            this_cluster_ids = cluster_meta[cluster_meta['cluster_id'] == cluster_id]['cell_specimen_id'].unique()
            mean_dropout_df = dropout_df.loc[this_cluster_ids].mean().unstack()
            ax[(i * n_cols)] = sns.heatmap(mean_dropout_df,
                                           cmap='RdBu',
                                           vmin=-1,
                                           vmax=1,
                                           ax=ax[(i * n_cols)],
                                           cbar=False, )

            # set title and labels
        #     ax[(i*n_cols)].set_title('cluster ' + str(i) + '\n' + str(fraction[0][0]) + '%, n=' + str(n_cells),  fontsize=14)
            ax[(i * n_cols)].set_title(str(fraction) + '%, n=' + str(n_cells), fontsize=14)
            ax[(i * n_cols)].set_yticks(np.arange(0.5, 4.5))
            ax[(i * n_cols)].set_yticklabels(mean_dropout_df.index.values, rotation=0, fontsize=15)
            ax[(i * n_cols)].set_ylim(0, 4)
            ax[(i * n_cols)].set_xlabel('')
            ax[(i * n_cols)].set_ylabel('cluster ' + str(i), fontsize=15)

            # 3. Plot by depth
            n_col = 2
            within_cluster_meta = \
                cluster_meta[cluster_meta['cluster_id'] == cluster_id].drop_duplicates('cell_specimen_id').groupby(
                    'binned_depth').count()[['cluster_id']]
            all_df = cluster_meta.drop_duplicates('cell_specimen_id').groupby('binned_depth').count()[['cluster_id']]
            fraction_depth = within_cluster_meta / all_df
            fraction_depth.reset_index(inplace=True)
            ax[(i * n_cols) + n_col] = sns.barplot(data=fraction_depth, orient='h',
                                                   y='binned_depth',
                                                   x='cluster_id',
                                                   # orient='h',
                                                   palette='gray',
                                                   ax=ax[(i * n_cols) + n_col])
            # set labels
            ax[(i * n_cols) + n_col].set_ylabel('depth (um)', fontsize=15)
            ax[(i * n_cols) + n_col].set_xlabel('')
            ax[(i * n_cols) + n_col].set_ylim(-0.5, len(depths) - 0.5)

            ax[(i * n_cols) + n_col].set_yticks(np.arange(0, len(depths)))
            ax[(i * n_cols) + n_col].set_yticklabels(depths, rotation=0)
            ax[(i * n_cols) + n_col].invert_yaxis()

            # 4. Plot by area
            n_col = 3
            within_cluster_meta = \
                cluster_meta[cluster_meta['cluster_id'] == cluster_id].drop_duplicates('cell_specimen_id').groupby(
                    'targeted_structure').count()[['cluster_id']]
            all_df = cluster_meta.drop_duplicates('cell_specimen_id').groupby('targeted_structure').count()[['cluster_id']]
            fraction_area = within_cluster_meta / all_df
            fraction_area.reset_index(inplace=True, drop=False)

            ax[(i * n_cols) + n_col] = sns.barplot(data=fraction_area,
                                                   # orient='h',
                                                   x='targeted_structure',
                                                   y='cluster_id',
                                                   palette='gray',
                                                   ax=ax[(i * n_cols) + n_col])
            # set labels
            ax[(i * n_cols) + n_col].set_xlabel('')
            ax[(i * n_cols) + n_col].set_ylabel('fraction cells\nper area', fontsize=15)
            ax[(i * n_cols) + n_col].set_xticklabels(areas, rotation=0)

            # plot mean traces

            n_col = 1
            # axes_column = 'cluster_id'
            hue_column = 'experience_level'
            hue_conditions = np.sort(cluster_mdf[hue_column].unique())
            timestamps = cluster_mdf['trace_timestamps'][0]
            xlim_seconds = [-1, 1.5]
            change = False
            omitted = True
            # xlabel = 'time (sec)'

            for c, hue in enumerate(hue_conditions):

                traces = cluster_mdf[(cluster_mdf['cluster_id'] == cluster_id) &
                                     (cluster_mdf[hue_column] == hue)].mean_trace.values
                for t in range(0, np.shape(traces)[0]):
                    traces[t] = signal.resample(traces[t], len(timestamps))
                ax[(i * n_cols) + n_col] = utils.plot_mean_trace(np.asarray(traces),
                                                                 timestamps, ylabel='response',
                                                                 legend_label=hue,
                                                                 color=palette_exp[c],
                                                                 interval_sec=1,
                                                                 plot_sem=False,
                                                                 xlim_seconds=xlim_seconds,
                                                                 ax=ax[(i * n_cols) + n_col])
                ax[(i * n_cols) + n_col] = utils.plot_flashes_on_trace(ax[(i * n_cols) + n_col], timestamps,
                                                                       change=change, omitted=omitted)
                ax[(i * n_cols) + n_col].axvline(x=0, ymin=0, ymax=1, linestyle='--', color='gray')
                ax[(i * n_cols) + n_col].set_title('')
                ax[(i * n_cols) + n_col].set_xlim(xlim_seconds)
                ax[(i * n_cols) + n_col].set_xlabel('')
                ax[(i * n_cols) + n_col].set_ylabel('response', fontsize=15)

        ax[(i * n_cols) + 2].set_xlabel('Fraction cells\nper depth')
        ax[(i * n_cols) + 3].set_xlabel('Area')
        ax[(i * n_cols) + 1].set_xlabel('Time (sec)')

        plt.suptitle(cell_type, x=0.54, y=1.01)
        plt.tight_layout()
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, 'clustering', cre_line + '_clusters_column')


def plot_clusters_compact_all_cre_lines(df, df_meta, labels_cre, save_dir=None):
    """
    plots dropout scores per cluster, per cre line, in a compact format
    df: reshaped dataframe of dropout scores for matched cells
    df_meta: metadata for each cell in df
    labels_cre: dict of cluster labels for each cre line
    """
    cells_table = loading.get_cell_table()
    cre_lines = np.sort(df_meta.cre_line.unique())[::-1]

    for cre_line in cre_lines:
        cell_type = df_meta[df_meta.cre_line == cre_line].cell_type.unique()[0]

        print(cre_line, cell_type)
        # cids = df_meta[df_meta['cre_line'] == cre_line]['cell_specimen_id']
        # df_sel = df.loc[cids]
        df_sel = df[cre_line]
        labels = labels_cre[cre_line]
        cluster_meta = pd.DataFrame(index=df_sel.index, columns=['cluster_id'], data=labels)
        cluster_meta = cluster_meta.merge(cells_table[['cell_specimen_id', 'cell_type', 'cre_line', 'experience_level',
                                                   'binned_depth', 'targeted_structure']], on='cell_specimen_id')
        cluster_meta = cluster_meta.drop_duplicates(subset='cell_specimen_id')
        cluster_meta.reset_index(inplace=True)

        dropout_df = df_sel.copy()

        # Set up the variables

        # cluster_ids = cluster_meta['cluster_id'].value_counts().index.values  # sort cluster ids by size
        cluster_ids = cluster_meta.groupby(['cluster_id']).count()[['cell_specimen_id']].sort_values(by='cell_specimen_id').index.values
        n_clusters = len(cluster_ids)

        # get number of animals per cluster
        # grouped_df = cluster_meta.groupby('cluster_id')
        # N_mice = grouped_df.agg({"mouse_id": "nunique"})

        # Set up figure
        n_rows = int(np.ceil(n_clusters / 3.))
        figsize = (5, 1.9 * n_rows)
        fig, ax = plt.subplots(n_rows, 3, figsize=figsize, sharex=True, sharey=True)
        ax = ax.ravel()
        for i, cluster_id in enumerate(cluster_ids[::-1]):

            # % of total cells in this cluster
            within_cluster_meta = cluster_meta[cluster_meta['cluster_id'] == cluster_id].drop_duplicates('cell_specimen_id').groupby(
                'cell_type').count()[['cluster_id']]
            all_df = cluster_meta.drop_duplicates('cell_specimen_id').groupby('cell_type').count()[['cluster_id']]
            n_cells = within_cluster_meta.cluster_id.values[0]
            fraction = within_cluster_meta / all_df
            fraction = np.round(fraction.cluster_id.values[0] * 100, 1)

            # 1. Mean dropout scores
            this_cluster_ids = cluster_meta[cluster_meta['cluster_id'] == cluster_id]['cell_specimen_id'].unique()
            mean_dropout_df = dropout_df.loc[this_cluster_ids].mean().unstack()
            ax[i] = sns.heatmap(mean_dropout_df,
                                cmap='RdBu',
                                vmin=-1,
                                vmax=1,
                                ax=ax[i],
                                cbar=False, )

            # set title and labels
            ax[i].set_title('Cluster ' + str(i) + '\n' + str(fraction) + '%, n=' + str(n_cells), fontsize=14)
            ax[i].set_yticks(np.arange(0.5, 4.5))
            ax[i].set_yticklabels(mean_dropout_df.index.values, rotation=0, fontsize=15)
            ax[i].set_ylim(0, 4)
            ax[i].set_xlabel('')

        plt.suptitle(cell_type, x=0.5, y=1.01)
        plt.subplots_adjust(wspace=0.4, hspace=0.8)
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, 'clustering', cre_line + '_clusters_compact')


def get_cluster_colors(labels):
    '''
    generates a list of unique colors for each cluster for plots
    :param labels: list of cluster labels, length of N cells
    :return: label_colors: a list of strings for color names
    '''

    color_map = get_cluster_color_map(labels)
    label_colors = []
    for label in labels:
        label_colors.append(color_map[label])
    return label_colors


def get_cluster_color_map(labels):
    '''
    # generates a dictionary of cluster label: color
    :param labels: list of cluster labels, length of N cells
    :return: dictionary color number: color string
    '''
    unique_labels = np.sort(np.unique(labels))
    color_map = {}
    # r = int(random.random() * 256)
    # g = int(random.random() * 256)
    # b = int(random.random() * 256)
    # step = 256 / len(unique_labels)
    for i in unique_labels:
        # r += step
        # g += step
        # b += step
        # r = int(r) % 256
        # g = int(g) % 256
        # b = int(b) % 256
        # color_map[i] = (r, g, b)
        color_map[i] = '#%06X' % random.randint(0, 0xFFFFFF)
    return color_map


def plot_N_clusters_by_cre_line(labels_cre, ax=None, palette=None):
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 3))

    if palette is None:
        palette = [(1.0, 0.596078431372549, 0.5882352941176471),
                   (0.6196078431372549, 0.8549019607843137, 0.8980392156862745),
                   (0.7725490196078432, 0.6901960784313725, 0.8352941176470589)]
    markersize = [14, 10, 10]
    linewidth = [4, 2, 2]
    for i, cre_line in enumerate(labels_cre.keys()):
        labels = labels_cre[cre_line]
        (unique, counts) = np.unique(labels, return_counts=True)
        sorted_counts = np.sort(counts)[::-1]
        frequencies = sorted_counts / sum(counts) * 100
        cumulative_sum = [0]
        for freq in frequencies:
            cumulative_sum.append(cumulative_sum[-1] + freq)

        ax.plot(range(0, len(cumulative_sum)), cumulative_sum, 'o-', color=palette[i],
                linewidth=linewidth[i], markersize=markersize[i])
        ax.hlines(y=80, xmin=-0.5, xmax=11, linestyle='--', color='Grey')
        ax.set_xlim([-0.5, 11])
        ax.set_xticks(np.arange(0, len(cumulative_sum)))
        ax.set_xlabel('Cluster number')
        ax.set_ylabel('Cumulative % of all cells')
    ax.legend(['Excitatory', 'SST inhibitory', 'VIP inhibitory'])

    return ax


def plot_random_subset_of_cells_per_cluster(cluster_meta, dropouts, save_dir=None):
    """
    plots dropout scores for up to 100 randomly selected cells from each cluster for each cre line on a single plot
    helpful to evaluate within cluster variability
    """

    experience_levels = np.sort(cluster_meta.experience_level.unique())
    features = processing.get_features_for_clustering()
    dropouts = dropouts.set_index('cell_specimen_id')

    for cre_line in get_cre_lines(cluster_meta):
        cluster_data = cluster_meta[cluster_meta.cre_line == cre_line].copy()
        cluster_data = cluster_data.reset_index()
        cluster_data = cluster_data.sort_values(by=['targeted_structure', 'binned_depth'])
        cluster_labels = cluster_data[cluster_data.cre_line == cre_line].cluster_id.unique()

        for cluster_id in cluster_labels:
            cluster_csids = cluster_data[cluster_data.cluster_id == cluster_id].cell_specimen_id.values
            print(len(cluster_csids), 'cells in cluster', cluster_id)
            if len(cluster_csids) < 100:
                n_cells = len(cluster_csids)
            else:
                n_cells = 100

            print('selecting a random subset of', n_cells)
            cluster_csids = random.sample(list(cluster_csids), n_cells)

            figsize = (20, 20)
            fig, ax = plt.subplots(10, 10, figsize=figsize, sharex=True, sharey=True)
            ax = ax.ravel()
            for i, cell_specimen_id in enumerate(cluster_csids[:n_cells]):

                cell_info = cluster_meta.loc[cell_specimen_id]['targeted_structure'] + '_' + str(cluster_meta.loc[cell_specimen_id]['imaging_depth'])
                mean_dropouts = dropouts.loc[cell_specimen_id].groupby('experience_level').mean()[features]
                ax[i] = sns.heatmap(mean_dropouts.T, cmap='Blues', vmin=0, vmax=1, ax=ax[i], cbar=False)  # cbar_kws={'shrink':0.7, 'label':model_output_type})
                ax[i].set_title(str(cell_specimen_id) + '_' + cell_info, fontsize=10)
                ax[i].set_ylim(0, 4)
                ax[i].set_yticks(np.arange(0.5, len(features) + 0.5))
                ax[i].set_yticklabels(features, fontsize=14)
                ax[i].set_xlabel('')
            for i in range(90, 100):
                ax[i].set_xticklabels(experience_levels, rotation=90, fontsize=14)
            fig.tight_layout()
            fig.subplots_adjust(wspace=0.3)
            fig.suptitle(get_cell_type_for_cre_line(cre_line, cluster_meta) + ' cluster ' + str(cluster_id), x=0.5, y=1.01)
            filename = cre_line + '_cluster_' + str(cluster_id)
            if save_dir:
                utils.save_figure(fig, figsize, save_dir, 'dropout_heatmaps_per_cluster', filename)


### updated all cre clustering plots ###


def remap_coding_scores_to_session_colors(coding_scores):
    """
    coding_scores is an array where rows are cells (or cluster ids) and columns are experience level / coding feature combinations
    """
    coding_scores_remapped = coding_scores.copy()


    colors = utils.get_experience_level_colors()
    # colors = c_vals # Kyle's colors
    coding_score_cmap = matplotlib.colors.LinearSegmentedColormap.from_list("", ["white", colors[0], "white", colors[1],
                                                                                 "white", colors[2]])

    # familiar sessions are in scale of 0-1 already
    # add 2 to novel sessions to make them in the scale of colors[1]
    coding_scores_remapped.loc[:, (slice(None), "Novel")] += 2
    coding_scores_remapped.loc[:, (slice(None), "Novel +")] += 4

    # return max value for plotting
    vmax = 5

    return coding_scores_remapped, coding_score_cmap, vmax

### basic clustering analysis functions ###

def get_cluster_means(feature_matrix, cluster_meta):
    """
    adds cluster_id column to feature_matrix then groups by the cluster ID to compute the mean of each cluster
    """
    cluster_means = feature_matrix.merge(cluster_meta[['cluster_id']], on='cell_specimen_id').groupby('cluster_id').mean()
    # reset column values so they arent tuples
    columns = pd.MultiIndex.from_tuples(cluster_means.columns)
    cluster_means.columns = columns
    return cluster_means


def get_cre_line_means(feature_matrix, cluster_meta):
    """
    adds cluster_id column to feature_matrix then groups by the cre line to compute the mean of each cre line
    """
    cre_line_means = feature_matrix.merge(cluster_meta[['cre_line']], on='cell_specimen_id').groupby('cre_line').mean()
    # reset column values so they arent tuples
    columns = pd.MultiIndex.from_tuples(cre_line_means.columns)
    cre_line_means.columns = columns
    return cre_line_means


def get_clean_labels_for_coding_scores_df(coding_scores, columns=False):
    """
    coding_scores should be a data frame with cells or clusters as colums (or indices) and
    (coding score category - experience level) as multi-index columms (or indices)
    specify axis to transform by setting columns to True or False
    """
    if columns:
        experience_level_labels = coding_scores.columns.get_level_values(1)
    else:
        experience_level_labels = coding_scores.index.get_level_values(1)
    exp_level_abbreviations = [exp_level.split(' ')[0][0] if len(exp_level.split(' ')) == 1 else exp_level.split(' ')[0][0] + exp_level.split(' ')[1][:2] for exp_level in experience_level_labels]
    # manually label feature categories
    # feature_labels = ['', 'images', '', '', 'omissions', '', '', 'behavioral', '', '', 'task', '']
    # new_labels = pd.MultiIndex.from_arrays((feature_labels, exp_level_abbreviations))
    new_labels = exp_level_abbreviations
    return new_labels


def color_yaxis_labels_by_experience(ax):
    """
    iterates through y-axis tick labels and sets them to experience level colors in an alternating way,
    assuming that the labels are in [F, N, N+] order for the 4 feature categories (images, omission, behvaioral, task)
    """
    c_vals = utils.get_experience_level_colors()
    [t.set_color(i) for (i,t) in zip([
            c_vals[0], c_vals[1], c_vals[2], c_vals[0], c_vals[1], c_vals[2],
            c_vals[0], c_vals[1], c_vals[2], c_vals[0], c_vals[1], c_vals[2]
        ], ax.yaxis.get_ticklabels())]


def color_xaxis_labels_by_experience(ax):
    """
    iterates through x-axis tick labels and sets them to experience level colors in an alternating way,
    assuming that the labels are in [F, N, N+] order for the 4 feature categories (images, omission, behvaioral, task)
    """
    c_vals = utils.get_experience_level_colors()
    [t.set_color(i) for (i,t) in zip([
            c_vals[0], c_vals[1], c_vals[2], c_vals[0], c_vals[1], c_vals[2],
            c_vals[0], c_vals[1], c_vals[2], c_vals[0], c_vals[1], c_vals[2]
        ], ax.xaxis.get_ticklabels())]

def plot_cre_line_means_heatmap(cre_line_means, cmap, vmax, session_colors=True, colorbar=False,
                                save_dir=None, folder=None, ax=None):
    """
    plots a heatmap of mean coding score values for each cre line with a given colormap and vmax
    cre_line_means: dataframe with cre lines as columns and feature-experience combinations as rows
    """
    if ax is None:
        figsize = (8,5)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.heatmap(cre_line_means, cmap=cmap, vmin=0, vmax=vmax, square=True, cbar=colorbar, ax=ax)
    sns.despine(ax=ax, top=False, right=False, left=False, bottom=False, offset=None, trim=False)
    ax.set_ylabel('')
    ax.set_xticklabels([utils.get_abbreviated_cell_type(cre_line) for cre_line in cre_line_means.columns.values])
    ax.set_xlabel('')
    ax.set_title('Avg.\ncoding')
    # dotted gray lines in between feature categories
    for y in [3, 6, 9]:
        ax.axhline(y=y, xmin=0, xmax=cre_line_means.shape[0], color='gray', linestyle='--', linewidth=1)

    if session_colors:
        # colorize y axis labels
        color_yaxis_labels_by_experience(ax)
    # rotate labels
    ax.set_yticklabels(cre_line_means.index, rotation=0)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cre_line_means')

    return ax

def plot_cre_line_means_remapped(feature_matrix, cluster_meta, session_colors=True, experience_index=None, save_dir=None, folder=None):
    """
    Get the average coding score values for each cre line, remap the colormap to use session colors,
    Translate the dataframe so that cre lines are columns and rows are feature-experience combos,
    abbreviate the labels for aesthetics, then plot
    """
    cre_line_means = get_cre_line_means(feature_matrix, cluster_meta)

    if session_colors:
        assert experience_index is None, 'Use only one of session_colors or experience_index'
    
    if session_colors:
        cre_line_means_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(cre_line_means)
    else:
        cre_line_means_remapped = cre_line_means.copy()
        coding_score_cmap = utils.get_experience_level_cmap()[experience_index]
        vmax = 1
    cre_line_means_remapped = cre_line_means_remapped.T.copy()

    # relabel dataframe indices to be abbreviated
    new_labels = get_clean_labels_for_coding_scores_df(cre_line_means_remapped, columns=False)
    cre_line_means_remapped.index = new_labels

    plot_cre_line_means_heatmap(cre_line_means_remapped, coding_score_cmap, vmax, session_colors, colorbar=False,
                                save_dir=save_dir, folder=folder, ax=None)


def plot_cluster_means_heatmap(cluster_means, cmap, vmax, clusters_as_rows=True,
                               colorbar=False, ax=None, session_colors=True):
    """
    plots a heatmap of cluster mean value with a given colormap and vmax
    cluster_means: dataframe with clusters as columns and feature-experience combinations as rows
    """
    if ax is None:
        figsize = (5, 5)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.heatmap(cluster_means, cmap=cmap, vmin=0, vmax=vmax, square=True, cbar=colorbar, ax=ax)
    sns.despine(ax=ax, top=False, right=False, left=False, bottom=False, offset=None, trim=False)

    if clusters_as_rows:
        ax.set_xlabel('')
        ax.set_ylabel('Cluster ID')
        # ax.set_title('Cluster averages')
        # dotted gray lines in between feature categories
        for x in [3, 6, 9]:
            ax.axvline(x=x, ymin=0, ymax=cluster_means.shape[0], color='gray', linestyle='--', linewidth=1)

        # label feature categories on right
        fontsize = 14
        rotation = 0
        features = processing.get_feature_labels_for_clustering()
        y_loc = -0.3

        feature_colors, feature_labels_dict = get_feature_colors_and_labels()

        for i, feature in enumerate(features):
            if feature == 'all-images':
                features[i] = 'images'
        ax.text(s=features[0], y=y_loc, x=1.5, rotation=rotation, color=feature_colors[0], fontsize=fontsize, va='center', ha='center')
        ax.text(s=features[1], y=y_loc, x=4.4, rotation=rotation, color=feature_colors[1], fontsize=fontsize, va='center', ha='center')
        ax.text(s=features[2], y=y_loc, x=7.5, rotation=rotation, color=feature_colors[2], fontsize=fontsize, va='center', ha='center')
        ax.text(s=features[3], y=y_loc, x=10.5, rotation=rotation, color=feature_colors[3], fontsize=fontsize, va='center', ha='center')

        # colorize y axis labels
        if session_colors:
            color_xaxis_labels_by_experience(ax)
    else:
        ax.set_ylabel('')
        ax.set_xlabel('Cluster ID')
        ax.set_title('Cluster averages')
        # dotted gray lines in between feature categories
        for y in [3, 6, 9]:
            ax.axhline(y=y, xmin=0, xmax=cluster_means.shape[0], color='gray', linestyle='--', linewidth=1)

        # label feature categories on right
        fontsize = 12
        rotation = -90
        features = processing.get_feature_labels_for_clustering()
        x_loc = cluster_means.shape[1]+.25
        for i,feature in enumerate(features):
            if feature == 'all-images':
                features[i] = 'images'
        ax.text(s=features[0], x=x_loc, y=1.5, rotation=rotation, color='black', fontsize=fontsize, va='center', ha='left')
        ax.text(s=features[1], x=x_loc, y=4.4, rotation=rotation, color='black', fontsize=fontsize, va='center', ha='left')
        ax.text(s=features[2], x=x_loc, y=7.5, rotation=rotation, color='black', fontsize=fontsize, va='center', ha='left')
        ax.text(s=features[3], x=x_loc, y=10.5, rotation=rotation, color='black', fontsize=fontsize, va='center', ha='left')

        # colorize y axis labels
        if session_colors:
            color_yaxis_labels_by_experience(ax)

    return ax


def plot_cluster_means_remapped(feature_matrix, cluster_meta, clusters_as_rows=True,
                                session_colors=True, experience_index=None, save_dir=None, folder=None, ax=None):
    """
    Get the average coding score values for each cluster, remap the colormap to use session colors,
    Translate the dataframe so that clusters are columns and rows are feature-experience combos,
    abbreviate the labels for aesthetics, then plot
    """

    if session_colors:
        assert experience_index is None, 'Use only one of session_colors or experience_index'
    # compute cluster means
    cluster_means = get_cluster_means(feature_matrix, cluster_meta)
    # remap to session colors
    if session_colors:
        cluster_means_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(cluster_means)
    else:
        cluster_means_remapped = cluster_means.copy()
        coding_score_cmap = utils.get_experience_level_cmap()[experience_index]
        vmax = 1

    cluster_means_remapped = cluster_means_remapped.T.copy()
    # relabel dataframe indices to be abbreviated
    new_labels = get_clean_labels_for_coding_scores_df(cluster_means_remapped, columns=False)
    cluster_means_remapped.index = new_labels
    # make the plot
    if ax is None:
        figsize = (5,5)
        fig, ax = plt.subplots(figsize=figsize)
    if clusters_as_rows:
        ax = plot_cluster_means_heatmap(cluster_means_remapped.T, coding_score_cmap, vmax,
                                        clusters_as_rows=True, colorbar=False, ax=ax,
                                        session_colors=session_colors)
        ax.set_xticklabels(new_labels, rotation=0)
        ax.set_yticklabels(np.sort(cluster_meta.cluster_id.unique()), rotation=0)
        plt.suptitle('Cluster means', x=0.51, y=.96, fontsize=18)
    else:
        ax = plot_cluster_means_heatmap(cluster_means_remapped, coding_score_cmap, vmax,
                                        clusters_as_rows=False, colorbar=False, ax=ax, session_colors=session_colors)
        ax.set_yticklabels(new_labels, rotation=0)
    # save
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cluster_means_remapped')
    return ax

def plot_mean_shuffled_feature_matrix(shuffled_feature_matrices, cluster_meta, session_colors=False, experience_index=None, save_dir=None, folder=''):
    '''
    Plot the mean of shuffled feature matrices for each cre line
    Inputs:
    - shuffled_feature_matrices (list of DataFrames): list of DataFrames containing shuffled feature matrices
    - cluster_meta (DataFrame): DataFrame containing cluster metadata

    '''
    if session_colors:
        assert experience_index is None, "session_colors must be False to use experience_index"
    
    cre_lines = np.sort(cluster_meta.cre_line.unique())
    n_boots =np.arange(len(shuffled_feature_matrices))
    figsize=(len(cre_lines) * 3, 2.5)

    fig, ax = plt.subplots(1, len(cre_lines), figsize=figsize, sharey='row')
    for c, cre_line in enumerate(cre_lines):
        cluster_meta_cre = cluster_meta[cluster_meta.cre_line == cre_line]
        cids = cluster_meta_cre.index.values
        feature_matrix_cre = None
        for n, n_boot in enumerate(n_boots):
            if n == 0:
                feature_matrix = shuffled_feature_matrices[n]
                feature_matrix_cre = feature_matrix.loc[cids]
            else:
                feature_matrix = shuffled_feature_matrices[n]
                feature_matrix_cre.append(feature_matrix.loc[cids], ignore_index=True)
        
        if session_colors:
            feature_matrix_remapped, remapped_cmap, vmax = remap_coding_scores_to_session_colors(feature_matrix_cre)
        else:
            feature_matrix_remapped = feature_matrix.copy()
            vmax = 1
            remapped_cmap = utils.get_experience_level_cmap()[experience_index]

        mean_feature_matrix = feature_matrix_remapped.mean().unstack()
        if 'all-images' in mean_feature_matrix.index.values:
            features = processing.get_features_for_clustering()
        else:
            features = processing.get_feature_labels_for_clustering()
        mean_feature_matrix = mean_feature_matrix.loc[features]
        ax[c] = sns.heatmap(mean_feature_matrix, cmap=remapped_cmap, ax=ax[c], vmin=0, vmax=vmax)
        ax[c].set_title(processing.get_cell_type_for_cre_line(cre_line))
    plt.suptitle('Cell ID shuffle', y=1.1)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'mean_shuffled_feature_matrix_by_cre_line')
    return ax


def plot_mean_cluster_heatmaps_remapped(feature_matrix, cluster_meta, cre_line=None, session_colors=True,
                                        experience_index=None, abbreviate_features=False, abbreviate_experience=True,
                                        sort_by='cluster_id', cluster_order=None, plot_as_rows=False, fontsize=14,
                                        annotate=False, save_dir=None, folder=None, ax=None, suffix=''):
    """
    Plot mean cluster heatmaps with remapped coding scores.

    Parameters:
    - feature_matrix_remapped (DataFrame): DataFrame containing remapped coding scores
    - remapped_cmap (str or Colormap): Colormap for the heatmap
    - vmax (float): Maximum value for the heatmap color scale
    - cluster_meta (DataFrame): DataFrame containing cluster metadata
    - clusters (list): List of cluster IDs
    - n_clusters_to_plot (int): Number of clusters to plot
    - sort_by (str): options are 'cluster_id' and 'cluster_size'
    - save_dir (str, optional): Directory to save the figure
    - folder (str, optional): Folder name for saving the figure
    """

    if cre_line is not None:
        cluster_meta = cluster_meta[cluster_meta.cre_line==cre_line]
        cell_type = processing.get_cell_type_for_cre_line(cre_line)
    else:
        cell_type = 'all matched cells'

    if cluster_order is None:
        if sort_by == 'cluster_size':
            clusters = cluster_meta['cluster_id'].value_counts().index.values
        elif sort_by == 'cluster_id':
            clusters = np.sort(cluster_meta.cluster_id.unique())
        else:
            clusters = np.sort(cluster_meta.cluster_id.unique())
    else:
        clusters = cluster_order

    if session_colors:
        assert experience_index is None, "session_colors must be False to use experience_index"

    if session_colors:
        feature_matrix_remapped, remapped_cmap, vmax = remap_coding_scores_to_session_colors(feature_matrix)
    else:
        feature_matrix_remapped = feature_matrix.copy()
        vmax = 1
        remapped_cmap = utils.get_experience_level_cmap()[experience_index]

    if ax is None:
        format = True
        if plot_as_rows:
            figsize = (3, 2 * len(clusters))
            fig, ax = plt.subplots(len(clusters), 1, figsize=figsize, sharex=True, sharey=True)
            ax = ax.ravel()
        else:
            figsize = (2.5*len(clusters), 1.7)
            fig, ax = plt.subplots(1, len(clusters), figsize=figsize, sharex=True, sharey=True)
            ax = ax.ravel()
    else:
        format = False


    # loop through clusters in sorted order
    for i, cluster_id in enumerate(clusters):
        this_cluster_csids = cluster_meta[cluster_meta.cluster_id==cluster_id].index.values

        mean_dropout_df = feature_matrix_remapped.loc[this_cluster_csids].mean().unstack()
        if 'all-images' in mean_dropout_df.index.values: 
            features = processing.get_features_for_clustering()
        else:
            features = processing.get_feature_labels_for_clustering()
        mean_dropout_df = mean_dropout_df.loc[features]  # order regressors in a specific order

        ax[i] = sns.heatmap(mean_dropout_df, cmap=remapped_cmap, vmin=0, vmax=vmax, ax=ax[i], cbar=False, cbar_kws={'label': 'coding score'})
        sns.despine(ax=ax[i], top=False, right=False, left=False, bottom=False)
        # ax[i] = plot_dropout_heatmap(cluster_meta.loc[this_cluster_csids], feature_matrix_remapped.loc[this_cluster_csids],
        #                 cluster_id, cre_line=None, cbar=False,
        #                  abbreviate_features=False, abbreviate_experience=True,
        #                  cluster_size_in_title=True, small_fontsize=False, ax=ax[i])

        # fraction is number of cells in this cluster vs all cells in this cre line
        fraction_cluster = len(this_cluster_csids) / float(len(cluster_meta))
        fraction = np.round(fraction_cluster * 100, 1)
        # set title and labels
        if annotate:
            # ax[i].set_title(
            #     'Cluster ' + str(cluster_id) + '\n' + str(fraction) + '% n=' + str(len(this_cluster_csids)), fontsize=fontsize)
            ax[i].set_xlabel('')
            ax[i].set_ylabel(str(fraction) + '%', fontsize=fontsize+2)
        else:
            # ax[i].set_ylabel('cluster ' + str(cluster_id)+'\n'+str(fraction) + '%', fontsize=fontsize)
            # ax[i].set_title(str(fraction) + '%, n=' + str(len(this_cluster_csids)), fontsize=fontsize)
            ax[i].set_xlabel('')
        if format:
            ax[i].set_title('Cluster ' + str(cluster_id) + '\n' + str(fraction) + '% n=' + str(len(this_cluster_csids)), fontsize=fontsize)

        ax[i].set_yticks(np.arange(0.5, len(mean_dropout_df.index.values)+0.5))
        if abbreviate_features:
        # set yticks to abbreviated feature labels
            feature_abbreviations = get_abbreviated_features(mean_dropout_df.index.values)
            ax[i].set_yticklabels(feature_abbreviations, rotation=0, fontsize=fontsize)
        else:
            ax[i].set_yticklabels(mean_dropout_df.index.values, rotation=0, fontsize=fontsize)

        ax[i].set_xticks(np.arange(0.5, len(mean_dropout_df.columns.values)+0.5))
        if abbreviate_experience:
            # set xticks to abbreviated experience level labels
            xticklabels = get_abbreviated_experience_levels(mean_dropout_df.columns.values)
            ax[i].set_xticklabels(xticklabels, rotation=0, fontsize=fontsize+2)
            if session_colors:
                color_xaxis_labels_by_experience(ax[i])
        else:
            xticklabels = mean_dropout_df.columns.values
            ax[i].set_xticklabels(xticklabels, rotation=0, fontsize=fontsize)
        if annotate is False:
            ax[i].set_xticklabels('')
    ax[i].set_xticklabels(xticklabels)

    if plot_as_rows:
        ax[0].set_title('Cluster means', fontsize=12)

    if format:
        if plot_as_rows:
            fig.suptitle(cell_type, x=0.65, y=1.0)
            plt.subplots_adjust(hspace=0.4, wspace=0.25)
            # plt.tight_layout()
        else:
            fig.suptitle(cell_type, x=0.46, y=1.4)
            plt.subplots_adjust(hspace=0.4, wspace=0.25)
            # plt.tight_layout()

    if save_dir:
        filename = 'mean_cluster_heatmaps_remapped_' + cell_type + '_sort_by_' + sort_by + suffix
        utils.save_figure(fig, figsize, save_dir, folder, filename)

    return ax


def plot_coding_score_heatmap_remapped(cluster_meta, feature_matrix, sort_by='cluster_id',
                                        session_colors=True, experience_index=None, title='',
                                        save_dir=None, folder=None, suffix='', ax=None):
    """
    Plot heatmap of all cells coding scores, sorted by cluster_id (or some other column of cluster_meta)
    with lines between clusters.

    cluster_meta: dataframe of cell metadata, indexed by cell_specimen_id, with the cluster_id for each cell_specimen_id
    feature_matrix: dataframe of coding score values, indexed by cell_specimen_id
    sort_by: column in cluster_meta to sort the cells by, should be 'cluster_id' or similar identifier for what cluster / group a cell belongs to
            if 'sort_by' is 'cluster_size', the size of clusters will be computed and added as a column to cluster_meta to facilitate sorting
    orient: 'horiz' or 'vert'; whether to orient the plot vertically (cells on y axis, coding socres on x) or horizontally (cells on x axis, coding scores on y)
    session_colors: if True, will plot the coding score values using the color of the experience level for that coding score
                    if False, default colormap will be used ("Blues_r")
    experience_index: index of the experience level in the color map to use for coloring the heatmap
    """
    if session_colors:
        assert experience_index is None, "session_colors must be False to use experience_index"

    if sort_by is not None:
        if sort_by == 'cluster_size':
            cluster_order = cluster_meta['cluster_id'].value_counts().index.values
            cluster_meta['size_sort_cluster_id'] = [np.where(cluster_order == label)[0][0] for label in cluster_meta.cluster_id.values]
            sort_by = 'size_sort_cluster_id'
        elif sort_by == 'cluster_id':
            cluster_order = np.sort(cluster_meta.cluster_id.unique())
        sorted_cluster_meta = cluster_meta.sort_values(by=sort_by)
        label_values = sorted_cluster_meta[sort_by].values
        n_clusters = len(sorted_cluster_meta[sort_by].unique())
    else:
        sorted_cluster_meta = cluster_meta.copy()
    cell_order = sorted_cluster_meta.index.values

    # get data from feature matrix for this set of cells
    coding_scores_sorted = feature_matrix.loc[cell_order].copy()

    # remap coding scores to experience level colors
    if session_colors:
        coding_scores_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(coding_scores_sorted)
        cbar = False
    else:
        coding_scores_remapped = coding_scores_sorted.copy()
        vmax = 1
        coding_score_cmap = utils.get_experience_level_cmap()[experience_index]
        cbar = True

    # translate so rows are feature-exp combos and columns are cells
    coding_scores_remapped = coding_scores_remapped.T.copy()

    # relabel dataframe indices to be abbreviated experience labels (without feature categories)
    new_labels = get_clean_labels_for_coding_scores_df(coding_scores_remapped, columns=False)
    coding_scores_remapped.index = new_labels

    if ax == None:
        figsize = (12,5)
        figsize = (8, 5)
        fig, ax = plt.subplots(figsize=figsize)

    ax = sns.heatmap(coding_scores_remapped, cmap=coding_score_cmap, ax=ax, vmin=0, vmax=vmax,
                        robust=True, cbar=cbar, cbar_kws={"drawedges": False, "shrink": 0.7, "label": 'coding score'})

    # dotted gray lines in between feature categories
    for y in [3, 6, 9]:
        ax.axhline(y=y, xmin=0, xmax=coding_scores_remapped.shape[0], color='gray', linestyle='--', linewidth=1)

    # y-axis formtting
    # ax.set_ylim(ax.get_ylim()[::-1])  # flip y axes so larger clusters are on top
    ax.set_ylabel('')
    ax.set_ylim(0, coding_scores_remapped.shape[0])
    # set y ticks to F, N, N+ with correct colors
    # ax.set_yticks(np.arange(n_clusters)+0.5)
    ax.set_yticklabels(new_labels, rotation=-90, va='center')
    ax.set_ylim(ax.get_ylim()[::-1])  # flip y axes so image clusters are on top

    if session_colors: # colorize y axis labels
        color_yaxis_labels_by_experience(ax)

    # x-axis formatting
    # iterate through clusters, get size of cluster, set tick location for middle of cluster
    if sort_by is not None:
        cell_count = 0
        cluster_ticks = []
        for cluster_id in cluster_order:
            n_cells_in_cluster = len(cluster_meta[cluster_meta['cluster_id']==cluster_id])
            cluster_ticks.append(cell_count + n_cells_in_cluster/2)
            cell_count += n_cells_in_cluster
        # plot bottom x labels for cluster IDS
        ax.set_xlabel('Cluster ID')
        ax.set_xticks(cluster_ticks)
        ax.set_xticklabels(cluster_order, rotation=-90)
        ax.set_xlim(0, coding_scores_remapped.shape[1])
        ax.invert_xaxis()

        # top x labels for cells
        ax2 = ax.twiny()
        # ax2.set_xlabel('cells')
        ax2.text(s='Cells', x=coding_scores_remapped.shape[1]/2, y=-0.5, ha='center')
        # ax.set_xlim(ax.get_xlim())
        ax2.set_xlim(0, coding_scores_remapped.shape[1])
        ax2.set_xticks([0, coding_scores_remapped.shape[1]])
        ax2.set_xticklabels((1, coding_scores_remapped.shape[1]+1), rotation=-90)
        ax2.invert_xaxis()
    else:
        # ax.set_xlim(0, coding_scores_remapped.shape[1])
        # ax.set_xticks([0, coding_scores_remapped.shape[1]])
        # ax.set_xticklabels((1, coding_scores_remapped.shape[1]+1), rotation=0)
        # ax.set_xlabel('Cells')

        # top x labels for cells
        ax2 = ax.twiny()
        # ax2.set_xlabel('cells')
        ax2.text(s='Cells', x=coding_scores_remapped.shape[1] / 2, y=-0.5, ha='center')
        # ax.set_xlim(ax.get_xlim())
        ax2.set_xlim(0, coding_scores_remapped.shape[1])
        ax2.set_xticks([0, coding_scores_remapped.shape[1]])
        ax2.set_xticklabels((1, coding_scores_remapped.shape[1] + 1), rotation=-90)
        ax.set_xticklabels('')
        ax.set_xlabel('')
        ax2.invert_xaxis()

        ax.tick_params(which='both', bottom=False, top=False, right=False, left=True,
                          labelbottom=False, labeltop=True, labelright=False, labelleft=True)

    if title:
        ax.set_title(title)

    # plot a line at the division point between clusters
    if sort_by is not None:
        cluster_divisions = np.where(np.diff(label_values) > 0)[0]
        for x in cluster_divisions:
            ax.vlines(x, ymin=0, ymax=coding_scores_remapped.shape[1], color='k')

    # label feature categories on left
    rotation = 0
    fontsize = 16
    features = processing.get_feature_labels_for_clustering()
    for i, feature in enumerate(features):
        if feature == 'all-images':
            features[i] = 'images'

    feature_colors, feature_labels_dict = get_feature_colors_and_labels()

    fontsize = 16
    rotation = -90
    xmin, xmax = ax.get_xlim()
    xmax = xmax + (xmax*.01)
    ax.text(s=features[0], x=xmax, y=1.5, rotation=rotation, color=feature_colors[0], fontsize=fontsize, va='center',
               ha='left')
    ax.text(s=features[1], x=xmax, y=4.5, rotation=rotation, color=feature_colors[1], fontsize=fontsize, va='center',
               ha='left')
    ax.text(s=features[2], x=xmax, y=7.5, rotation=rotation, color=feature_colors[2], fontsize=fontsize, va='center',
               ha='left')
    ax.text(s=features[3], x=xmax, y=10.5, rotation=rotation, color=feature_colors[3], fontsize=fontsize,
               ha='left', va='center')


    sns.despine(ax=ax, top=False, right=False, left=False, bottom=False, offset=None, trim=False)

    if save_dir:
        fig.subplots_adjust(wspace=0.7)
        n_clusters = len(cluster_meta.cluster_id.unique())
        if sort_by is None:
            sort_by = ''
        utils.save_figure(fig, figsize, save_dir, folder, 'feature_matrix_n_clusters_'+str(n_clusters)+'_remapped_'+sort_by+'_sort')
    return ax


def plot_coding_score_heatmap_matched(cluster_meta, feature_matrix, sort_by='cluster_id',
                                      cluster_order=None, session_colors=True, experience_index=None, title='',
                                      save_dir=None, folder=None, suffix='', ax=None, cluster_id_label_x=-2):
    """
    Plot heatmap of all cells coding scores, sorted by cluster_id (or some other column of cluster_meta)
    with each cluster on its own axis so all clusters are the same size.
    Plot has cells / clusters on y axis, and features / experience levels on x axis.

    cluster_meta: dataframe of cell metadata, indexed by cell_specimen_id, with the cluster_id for each cell_specimen_id
    feature_matrix: dataframe of coding score values, indexed by cell_specimen_id
    sort_by: column in cluster_meta to sort the cells by, should be 'cluster_id' or similar identifier for what cluster / group a cell belongs to
            if 'sort_by' is 'cluster_size', the size of clusters will be computed and added as a column to cluster_meta to facilitate sorting
    session_colors: if True, will plot the coding score values using the color of the experience level for that coding score
                    if False, default colormap will be used ("Blues_r")
    experience_index: index of the experience level in the color map to use for coloring the heatmap
    """
    if session_colors:
        assert experience_index is None, "session_colors must be False to use experience_index"

    if cluster_order is None:
        if sort_by is not None:
            if sort_by == 'cluster_size':
                cluster_order = cluster_meta['cluster_id'].value_counts().index.values
                cluster_meta['size_sort_cluster_id'] = [np.where(cluster_order == label)[0][0] for label in
                                                        cluster_meta.cluster_id.values]
                sort_by = 'size_sort_cluster_id'
            elif sort_by == 'cluster_id':
                cluster_order = np.sort(cluster_meta.cluster_id.unique())
            sorted_cluster_meta = cluster_meta.sort_values(by=sort_by)
            label_values = sorted_cluster_meta[sort_by].values
            n_clusters = len(sorted_cluster_meta[sort_by].unique())
        else:
            sorted_cluster_meta = cluster_meta.copy()
        cell_order = sorted_cluster_meta.index.values
        # get data from feature matrix for this set of cells
        coding_scores_sorted = feature_matrix.loc[cell_order].copy()
    else:
        cluster_order = cluster_order
        coding_scores_sorted = feature_matrix.copy()


    # remap coding scores to experience level colors
    if session_colors:
        coding_scores_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(
            coding_scores_sorted)
        cbar = False
    else:
        coding_scores_remapped = coding_scores_sorted.copy()
        vmax = 1
        coding_score_cmap = utils.get_experience_level_cmap()[experience_index]
        cbar = False

    # translate so rows are feature-exp combos and columns are cells
    # coding_scores_remapped = coding_scores_remapped.T.copy()

    # relabel dataframe indices to be abbreviated experience labels (without feature categories)
    new_labels = get_clean_labels_for_coding_scores_df(coding_scores_remapped, columns=True)
    coding_scores_remapped.columns = new_labels

    # cell type colors for row labels
    cell_type_colors_dict = dict(zip(utils.get_cell_types(), utils.get_cell_type_colors()))

    if ax is None:
        figsize = (5, 10)
        fig, ax = plt.subplots(len(cluster_order), 1, figsize=figsize, sharex=True)
        plt.subplots_adjust(wspace=0, hspace=0)

    total_cells = sum(
        (cluster_meta.cluster_id == cid).sum() for cid in cluster_order
    )

    middle_cluster = int(len(cluster_order) // 2)

    for i, cluster_id in enumerate(cluster_order):

        this_cluster_meta = cluster_meta[cluster_meta.cluster_id == cluster_id]
        this_cluster_meta = this_cluster_meta.sort_values(by='cre_line')
        this_cluster_ids = this_cluster_meta.index.values

        this_cluster_scores = coding_scores_remapped.loc[this_cluster_ids]

        ax[i] = sns.heatmap(this_cluster_scores, cmap=coding_score_cmap, ax=ax[i], vmin=0, vmax=vmax,
                            robust=True, cbar=cbar,
                            cbar_kws={"drawedges": False, "shrink": 0.7, "label": 'coding score'})

        # dotted gray lines in between feature categories
        for x in [3, 6, 9]:
            ax[i].axvline(x=x, ymin=0, ymax=this_cluster_scores.shape[0], color='gray', linestyle='--', linewidth=1)
        sns.despine(ax=ax[i], top=False, right=False, left=False, bottom=False, offset=None, trim=False)

        # # y-axis formatting
        ax2 = ax[i].twinx()
        ax2.set_ylim(0, this_cluster_scores.shape[0])
        ax2.set_yticks([0, this_cluster_scores.shape[0]])
        ax2.set_yticklabels('')
        # ax[i].set_yticklabels((this_cluster_scores.shape[0]+1, ''), rotation=0, fontsize=12)
        n_cluster_cells = this_cluster_scores.shape[0]
        pct = 100 * n_cluster_cells / total_cells if total_cells else 0
        ax2.set_ylabel('n=' + str(n_cluster_cells),
                       fontsize=10, rotation=90, ha='center', va='bottom')

        if i == middle_cluster:
            # ax[i].text(s='  Cells', y=this_cluster_scores.shape[0]/2, x=14, ha='center', va='bottom', rotation=90)
            ax[i].text(s='Cluster ID', y=this_cluster_scores.shape[0] / 2, x=cluster_id_label_x, ha='center', rotation=90)

        ax[i].set_xticklabels('')
        ax[i].set_ylim(0, this_cluster_scores.shape[0])
        ax[i].set_yticks([0, this_cluster_scores.shape[0]])
        ax[i].set_yticklabels('')
        sns.despine(ax=ax[i], top=False, right=False, left=False, bottom=False, offset=None, trim=False)
        ax[i].set_ylabel(str(cluster_id), fontsize=14, rotation=0, va='center')

    ax[i].set_xticks(np.arange(0, len(new_labels)) + 0.5)
    ax[i].set_xticklabels(new_labels, rotation=0)
    if session_colors:  # colorize x axis labels
        color_xaxis_labels_by_experience(ax[i])


    # label feature categories on bottom
    rotation = 0
    fontsize = 15
    features = processing.get_feature_labels_for_clustering()
    for f, feature in enumerate(features):
        if feature == 'all-images':
            features[f] = 'images'

    feature_colors, feature_labels_dict = get_feature_colors_and_labels()

    fontsize = 15
    ymin, ymax = ax[0].get_ylim()
    ymax = ymax + (ymax * 0.22)
    ax[0].text(s=features[0].capitalize(), y=ymax, x=1.5, rotation=rotation, color=feature_colors[0], fontsize=fontsize, va='center',
               ha='center')
    ax[0].text(s=features[1].capitalize(), y=ymax, x=4.5, rotation=rotation, color=feature_colors[1], fontsize=fontsize, va='center',
               ha='center')
    ax[0].text(s=features[2].capitalize(), y=ymax, x=7.5, rotation=rotation, color=feature_colors[2], fontsize=fontsize, va='center',
               ha='center')
    ax[0].text(s=features[3].capitalize(), y=ymax, x=10.5, rotation=rotation, color=feature_colors[3], fontsize=fontsize, va='center',
               ha='center')

    if save_dir:
        fig.subplots_adjust(wspace=0.7)
        n_clusters = len(cluster_meta.cluster_id.unique())
        if sort_by is None:
            sort_by = ''
        if folder is None:
            folder = 'cluster_properties'
        utils.save_figure(fig, figsize, save_dir, folder, 'matched_feature_matrix_n_clusters_' + str(
            n_clusters) + '_remapped_' + sort_by + '_sort' + suffix)
    return ax


def plot_coding_score_heatmaps_horiz(cluster_meta, feature_matrix, sort_by='cluster_id',
                                     session_colors=True, experience_index=None, title='',
                                     label_twinx=True, save_dir=None, folder=None, suffix='', ax=None):
    """
    Plot heatmap of all cells coding scores, sorted by cluster_id (or some other column of cluster_meta)
    with lines between clusters. Rows are cells / clusters, cols are coding scores.

    cluster_meta: dataframe of cell metadata, indexed by cell_specimen_id, with the cluster_id for each cell_specimen_id
    feature_matrix: dataframe of coding score values, indexed by cell_specimen_id
    sort_by: column in cluster_meta to sort the cells by, should be 'cluster_id' or similar identifier for what cluster / group a cell belongs to
            if 'sort_by' is 'cluster_size', the size of clusters will be computed and added as a column to cluster_meta to facilitate sorting
    session_colors: if True, will plot the coding score values using the color of the experience level for that coding score
                    if False, default colormap will be used ("Blues_r")
    experience_index: index of the experience level in the color map to use for coloring the heatmap
    """
    if session_colors:
        assert experience_index is None, "session_colors must be False to use experience_index"

    if sort_by is not None:
        if sort_by == 'cluster_size':
            cluster_order = cluster_meta['cluster_id'].value_counts().index.values
            cluster_meta['size_sort_cluster_id'] = [np.where(cluster_order == label)[0][0] for label in
                                                    cluster_meta.cluster_id.values]
            sort_by = 'size_sort_cluster_id'
        elif sort_by == 'cluster_id':
            cluster_order = np.sort(cluster_meta.cluster_id.unique())
        sorted_cluster_meta = cluster_meta.sort_values(by=sort_by)
        label_values = sorted_cluster_meta[sort_by].values
        n_clusters = len(sorted_cluster_meta[sort_by].unique())
    else:
        sorted_cluster_meta = cluster_meta.copy()
    cell_order = sorted_cluster_meta.index.values

    # get data from feature matrix for this set of cells
    coding_scores_sorted = feature_matrix.loc[cell_order].copy()

    # remap coding scores to experience level colors
    if session_colors:
        coding_scores_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(
            coding_scores_sorted)
        cbar = False
    else:
        coding_scores_remapped = coding_scores_sorted.copy()
        vmax = 1
        coding_score_cmap = utils.get_experience_level_cmap()[experience_index]
        cbar = True

    # translate so rows are feature-exp combos and columns are cells
    # coding_scores_remapped = coding_scores_remapped.T.copy()

    # relabel dataframe indices to be abbreviated experience labels (without feature categories)
    new_labels = get_clean_labels_for_coding_scores_df(coding_scores_remapped, columns=True)
    coding_scores_remapped.columns = new_labels

    if ax is None:
        figsize = (4, 6)
        fig, ax = plt.subplots(figsize=figsize)

    ax = sns.heatmap(coding_scores_remapped, cmap=coding_score_cmap, ax=ax, vmin=0, vmax=vmax,
                     robust=True, cbar=cbar, cbar_kws={"drawedges": False, "shrink": 0.7, "label": 'coding score'})

    # dotted gray lines in between feature categories
    for x in [3, 6, 9]:
        ax.axvline(x=x, ymin=0, ymax=coding_scores_remapped.shape[0], color='gray', linestyle='--', linewidth=1)

    # x-axis formtting
    # ax.set_ylim(ax.get_ylim()[::-1])  # flip y axes so larger clusters are on top
    ax.set_xlabel('')
    ax.set_xlim(0, coding_scores_remapped.shape[1])
    ax.set_xticks(np.arange(0, len(new_labels)) + 0.5)
    ax.set_xticklabels(new_labels, rotation=0, fontsize=12)

    if session_colors:  # colorize y axis labels
        color_xaxis_labels_by_experience(ax)

    # y-axis formatting
    # iterate through clusters, get size of cluster, set tick location for middle of cluster
    if sort_by is not None:
        cell_count = 0
        cluster_ticks = []
        for cluster_id in cluster_order:
            n_cells_in_cluster = len(cluster_meta[cluster_meta['cluster_id'] == cluster_id])
            cluster_ticks.append(cell_count + n_cells_in_cluster / 2)
            cell_count += n_cells_in_cluster
        # plot bottom x labels for cluster IDS
        ax.set_ylabel('Cluster ID', fontsize=15)
        ax.set_yticks(cluster_ticks)
        ax.set_yticklabels(cluster_order, rotation=0, fontsize=12)
        ax.set_ylim(0, coding_scores_remapped.shape[0])

    else:
        ax.set_ylim(0, coding_scores_remapped.shape[0])
        ax.set_yticks([0, coding_scores_remapped.shape[0]])
        ax.set_yticklabels((1, coding_scores_remapped.shape[0] + 1), rotation=0)
        ax.set_ylabel('Cells', fontsize=14)

    ax.set_ylim(ax.get_ylim()[::-1])  # flip y axes so image clusters are on top

    ax2 = ax.twinx()
    ax2.set_yticks((0, coding_scores_remapped.shape[0]))
    ax2.set_yticklabels((coding_scores_remapped.shape[0], 0), rotation=0, fontsize=12)
    if label_twinx:
        ax2.set_ylabel('Cells', fontsize=14)
        # ax2.set_xticklabels('')

    # if title:
    #     ax.set_title(title)

    # plot a line at the division point between clusters
    if sort_by is not None:
        cluster_divisions = np.where(np.diff(label_values) > 0)[0]
        for y in cluster_divisions:
            ax.hlines(y, xmin=0, xmax=coding_scores_remapped.shape[1], color='k')

    # label feature categories on left
    rotation = 0
    fontsize = 16
    features = processing.get_feature_labels_for_clustering()
    for i, feature in enumerate(features):
        if feature == 'all-images':
            features[i] = 'images'

    # xmin = 300
    fontsize = 10
    yloc = -(len(cluster_meta) * 0.03)
    ax.text(s=features[0], y=yloc, x=1.5, rotation=rotation, color='black', fontsize=fontsize, va='center', ha='center')
    ax.text(s=features[1], y=yloc, x=4.5, rotation=rotation, color='black', fontsize=fontsize, va='center', ha='center')
    ax.text(s=features[2], y=yloc, x=7.5, rotation=rotation, color='black', fontsize=fontsize, va='center', ha='center')
    ax.text(s=features[3], y=yloc, x=10.5, rotation=rotation, color='black', fontsize=fontsize, va='center',
            ha='center')

    ax.text(s=title, y=yloc + yloc + yloc, x=6, rotation=rotation, color='black', fontsize=18, va='center', ha='center')

    sns.despine(ax=ax, top=False, right=False, left=False, bottom=False, offset=None, trim=False)

    if save_dir:
        fig.subplots_adjust(wspace=0.8)
        n_clusters = len(cluster_meta.cluster_id.unique())
        if sort_by is None:
            sort_by = ''
        utils.save_figure(fig, figsize, save_dir, folder, 'feature_matrix_n_clusters_' + str(
            n_clusters) + '_remapped_' + sort_by + '_sort_horiz' + suffix)
    return ax


def plot_percent_cells_per_cluster_all_cre(cluster_meta, col_to_group='cre_line', horiz=True,
                                           save_dir=None, folder='cluster_properties'):
    '''
    plots the percent of cells in each cre line belonging to each cluster as a barplot
    with one axis / row per cre line
    clusters on y axis, %
    '''

    tmp = cluster_meta.copy()
    tmp['cre_line'] = 'all'
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(tmp, col_to_group)
    n_cells_per_cluster['percent_cells'] = n_cells_per_cluster.fraction_per_cluster * 100

    if horiz:
        figsize = (1.5, 5)
        fig, ax = plt.subplots(figsize=figsize)
        # for i, cre_line in enumerate(utils.get_cre_lines()):
        # cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
        order = np.sort(cluster_meta.cluster_id.unique())
        ax = sns.barplot(data=n_cells_per_cluster, y='cluster_id', x='percent_cells', order=order, orient='h',
                         color='gray', width=0.5, ax=ax)
        ax.set_xlabel('Percent of cells\nin each cluster')
        ax.set_ylabel('Cluster ID')
        sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

        for cluster_id in order:
            percent = np.round(n_cells_per_cluster[n_cells_per_cluster.cluster_id == cluster_id].percent_cells.values[0], 1)
            ax.text(x=percent + 1, y=cluster_id - 1, s=str(percent), fontsize=10, color='gray', ha='left', va='center')

    else:
        figsize = (9, 3)
        fig, ax = plt.subplots(figsize=figsize)
        # for i, cre_line in enumerate(utils.get_cre_lines()):
        # cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
        order = np.sort(cluster_meta.cluster_id.unique())
        ax = sns.barplot(data=n_cells_per_cluster, x='cluster_id', y='percent_cells', order=order,
                         color='gray', width=0.5, ax=ax)
        ax.set_ylabel('Percent of cells\nin each cluster')
        ax.set_xlabel('Cluster ID')
        sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

        for cluster_id in order:
            percent = np.round(n_cells_per_cluster[n_cells_per_cluster.cluster_id == cluster_id].percent_cells.values[0], 1)
            ax.text(y=percent + 1, x=cluster_id - 1, s=str(percent), fontsize=10, color='gray', ha='center', va='center')

    ax.set_title('All cells')


    plt.subplots_adjust(hspace=0.5, wspace=0.3)

    if save_dir:
        if horiz:
            suffix = '_horiz'
        else:
            suffix = ''
        utils.save_figure(fig, figsize, save_dir, folder, 'percent_cells_per_cluster_all_cre'+suffix)


def plot_percent_cells_per_cluster_per_cre(cluster_meta, col_to_group='cre_line', match_height=False,
                                           cluster_order=None, save_dir=None, folder='cluster_properties'):
    '''
    plots the percent of cells in each cre line belonging to each cluster as a barplot
    with one axis / row per cre line
    clusters on y axis, %
    '''
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(cluster_meta, col_to_group)
    n_cells_per_cluster['percent_cells'] = n_cells_per_cluster.fraction_per_cluster*100


    if match_height:
        figsize = (5, 12)
    else:
        figsize = (5, 5)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True, sharex=True)
    for i, cre_line in enumerate(utils.get_cre_lines()):
        cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
        if cluster_order is not None:
            order = cluster_order.copy()
        else:
            order = np.sort(cluster_meta.cluster_id.unique())
        ax[i] = sns.barplot(data=cre_data, y='cluster_id', x='percent_cells', order=order, orient='h',
                            color='gray', width=0.5, ax=ax[i])
        ax[i].set_ylabel('')
        ax[i].set_xlabel('')
        ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3]) #.split(' ')[0])

        # plot percent in each cluster as text
        for cluster_id in order:
            try: # Not all cre lines have all clusters
                percent = np.round(cre_data[cre_data.cluster_id == cluster_id].percent_cells.values[0], 1)
                ax[i].text(x=percent + 1, y=cluster_id - 1, s=str(percent), fontsize=10, color='gray', ha='left', va='center')
            except:
                pass

    ax[1].set_xlabel('Percent of cells in each cluster')
    ax[0].set_ylabel('Cluster ID')
    sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

    plt.subplots_adjust(hspace=0.5, wspace=0.3)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'percent_cells_per_cluster_per_cre')


def plot_percent_cells_per_cluster_per_cre_dominant_feature(cluster_meta, col_to_group='cre_line', match_height=False, square=False,
                                                            cluster_order=None, save_dir=None, folder='cluster_properties', ax=None):
    '''
    plots the percent of cells in each cre line belonging to each cluster as a barplot
    with one axis / row per cre line
    clusters on y axis, %
    color by preferred GLM feature
    '''

    # percent cells per cre
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(cluster_meta, col_to_group)
    n_cells_per_cluster['percent_cells'] = n_cells_per_cluster.fraction_per_cluster * 100


    if 'dominant_feature_cluster' in cluster_meta:
        hue='dominant_feature_cluster'
        hue_order = ['null']+processing.get_features_for_clustering()
        feature_colors, feature_labels_dict = get_feature_colors_and_labels()
        feature_colors = [(0.5, 0.5, 0.5)] + feature_colors

        tmp = cluster_meta.groupby(['cre_line', 'cluster_id', 'dominant_feature_cluster']).count()[['cell_specimen_id']].reset_index()
        n_cells_per_cluster = n_cells_per_cluster.merge(tmp, on=['cre_line', 'cluster_id'])
        n_cells_per_cluster.loc[
            n_cells_per_cluster[n_cells_per_cluster.cluster_id == 1].index, 'dominant_feature_cluster'] = 'null'

    if match_height:
        figsize = (5, 10)
        suffix = '_matched_height'
        wspace = 0.3
    else:
        if square:
            figsize = (5, 5)
            wspace = 0.35
        else: 
            figsize = (5, 7)
            wspace = 0.4
        suffix = ''

    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True, sharex=True)
        own_fig = True
    else:
        fig = np.atleast_1d(ax)[0].get_figure()
        own_fig = False

    # each cre line
    for i, cre_line in enumerate(utils.get_cre_lines()):
        cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
        if cluster_order is not None:
            order = cluster_order.copy()
        else:
            order = np.sort(cluster_meta.cluster_id.unique())
        cre_clusters = np.sort(cre_data.cluster_id.unique())
        if hue:
            features = [cre_data[cre_data.cluster_id == cluster_id].dominant_feature_cluster.values[0] if cluster_id in cre_clusters else 'null' for cluster_id in order]
            colors = [feature_colors[hue_order.index(feature)] for feature in features]

            ax[i] = sns.barplot(data=cre_data, y='cluster_id', x='percent_cells', order=order, orient='h',
                                palette=colors, width=0.5, ax=ax[i])
        else:
            ax[i] = sns.barplot(data=cre_data, y='cluster_id', x='percent_cells', order=order, orient='h',
                                    color='gray', width=0.5, ax=ax[i])
        ax[i].set_ylabel('')
        ax[i].set_xlabel('')
        ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3]) #.split(' ')[0])

        # plot percent in each cluster as text
        for c, cluster_id in enumerate(order):
            try: # not all cell types have all clusters
                percent = np.round(cre_data[cre_data.cluster_id == cluster_id].percent_cells.values[0], 1)
                ax[i].text(x=percent + 1, y=c, s=str(percent), fontsize=10, color='gray', ha='left', va='center')
            except:
                pass

    ax[1].set_xlabel('% Cells')
    ax[0].set_ylabel('Cluster ID')
    # extend the automatic upper xlim by 5 to leave room for the percent text labels
    for _a in np.atleast_1d(ax):
        xmin, xmax = _a.get_xlim()
        _a.set_xlim(xmin, xmax + 5)
    # despine per-axis (not fig-level) so embedding in a composite leaves sibling panels untouched
    for _a in np.atleast_1d(ax):
        sns.despine(ax=_a, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

    if own_fig:
        plt.subplots_adjust(hspace=0.5, wspace=wspace)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'percent_cells_per_cluster_per_cre_dominant_feature'+suffix)

def plot_percent_cells_per_cluster_per_cre_and_all(cluster_meta, col_to_group='cre_line',
                                                   save_dir=None, folder='cluster_properties'):
    '''
    plots the percent of cells in each cre line belonging to each cluster as a barplot
    with one axis / row per cre line
    clusters on y axis, %
    '''

    # percent cells per cre
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(cluster_meta, col_to_group)
    n_cells_per_cluster['percent_cells'] = n_cells_per_cluster.fraction_per_cluster * 100

    # all cells
    tmp = cluster_meta.copy()
    tmp['cre_line'] = 'all'
    n_cells_per_cluster_all = processing.get_fraction_cells_per_cluster_per_group(tmp, col_to_group)
    n_cells_per_cluster_all['percent_cells'] = n_cells_per_cluster_all.fraction_per_cluster * 100


    if 'dominant_feature_cluster' in cluster_meta:
        hue='dominant_feature_cluster'
        hue_order = ['null']+processing.get_features_for_clustering()
        feature_colors, feature_labels_dict = get_feature_colors_and_labels()
        feature_colors = [(0.5, 0.5, 0.5)] + feature_colors

        tmp = cluster_meta.groupby(['cluster_id', 'dominant_feature_cluster']).count()[['cell_specimen_id']].reset_index()
        n_cells_per_cluster_all = n_cells_per_cluster_all.merge(tmp, on=['cluster_id'])
        n_cells_per_cluster_all.loc[
            n_cells_per_cluster_all[n_cells_per_cluster_all.cluster_id == 1].index, 'dominant_feature_cluster'] = 'null'

        tmp = cluster_meta.groupby(['cre_line', 'cluster_id', 'dominant_feature_cluster']).count()[['cell_specimen_id']].reset_index()
        n_cells_per_cluster = n_cells_per_cluster.merge(tmp, on=['cre_line', 'cluster_id'])
        n_cells_per_cluster.loc[
            n_cells_per_cluster[n_cells_per_cluster.cluster_id == 1].index, 'dominant_feature_cluster'] = 'null'


    figsize = (6, 5)
    fig, ax = plt.subplots(1, 4, figsize=figsize, sharey=True, sharex=True)

    # all cells
    i = 0
    all_data = n_cells_per_cluster_all[n_cells_per_cluster_all.cre_line == 'all']
    order = np.sort(cluster_meta.cluster_id.unique())
    if hue:
        all_data_clusters = np.sort(all_data.cluster_id.unique())
        features = [all_data[all_data.cluster_id == cluster_id].dominant_feature_cluster.values[0] if cluster_id in all_data_clusters else 'null' for cluster_id in order]
        colors = [feature_colors[hue_order.index(feature)] for feature in features]
        ax[i] = sns.barplot(data=all_data, y='cluster_id', x='percent_cells', order=order, orient='h',
                            palette=colors, width=0.5, ax=ax[i])
    else:
        ax[i] = sns.barplot(data=all_data, y='cluster_id', x='percent_cells', order=order, orient='h',
                            color='gray', width=0.5, ax=ax[i])
    ax[i].set_ylabel('')
    ax[i].set_xlabel('')
    ax[i].set_title('All cells')  # .split(' ')[0])
    # plot percent in each cluster as text
    for cluster_id in order:
        try:
            percent = np.round(all_data[all_data.cluster_id == cluster_id].percent_cells.values[0], 1)
            ax[i].text(x=percent + 1, y=cluster_id - 1, s=str(percent), fontsize=10, color='gray', ha='left',
                           va='center')
        except:
            pass

    # each cre line
    for i, cre_line in enumerate(utils.get_cre_lines()):
        cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
        order = np.sort(cluster_meta.cluster_id.unique())
        cre_clusters = np.sort(cre_data.cluster_id.unique())
        if hue:
            features = [cre_data[cre_data.cluster_id == cluster_id].dominant_feature_cluster.values[0] if cluster_id in cre_clusters else 'null' for cluster_id in order]
            colors = [feature_colors[hue_order.index(feature)] for feature in features]

            ax[i+1] = sns.barplot(data=cre_data, y='cluster_id', x='percent_cells', order=order, orient='h',
                                palette=colors, width=0.5, ax=ax[i+1])
        else:
            ax[i + 1] = sns.barplot(data=cre_data, y='cluster_id', x='percent_cells', order=order, orient='h',
                                    color='gray', width=0.5, ax=ax[i + 1])
        ax[i+1].set_ylabel('')
        ax[i+1].set_xlabel('')
        ax[i+1].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3]) #.split(' ')[0])

        # plot percent in each cluster as text
        for cluster_id in order:
            try: # not all cell types have all clusters
                percent = np.round(cre_data[cre_data.cluster_id == cluster_id].percent_cells.values[0], 1)
                ax[i+1].text(x=percent + 1, y=cluster_id - 1, s=str(percent), fontsize=10, color='gray', ha='left', va='center')
            except:
                pass

    ax[0].set_xlabel('Percent of cells in each cluster', ha='left')
    ax[0].set_ylabel('Cluster ID')
    sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

    plt.subplots_adjust(hspace=0.5, wspace=0.3)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'percent_cells_per_cluster_per_cre_and_all')


def plot_percent_cells_per_cluster_per_cre_dominant_feature_xaxis(cluster_meta, col_to_group='cre_line',
                                                                  match_height=True, cluster_order=None,
                                                                  sort_by=None, save_dir=None, folder='cluster_properties', ax=None):
    '''
    plots the percent of cells in each cre line belonging to each cluster as a barplot
    with one axis / row per cre line
    clusters on y axis, %
    color by preferred GLM feature
    '''

    # percent cells per cre
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(cluster_meta, col_to_group)
    n_cells_per_cluster['percent_cells'] = n_cells_per_cluster.fraction_per_cluster * 100

    if 'dominant_feature_cluster' in cluster_meta:
        hue = 'dominant_feature_cluster'
        hue_order = ['null'] + processing.get_features_for_clustering()
        feature_colors, feature_labels_dict = get_feature_colors_and_labels()
        feature_colors = [(0.5, 0.5, 0.5)] + feature_colors

        tmp = cluster_meta.groupby(['cre_line', 'cluster_id', 'dominant_feature_cluster']).count()[
            ['cell_specimen_id']].reset_index()
        n_cells_per_cluster = n_cells_per_cluster.merge(tmp, on=['cre_line', 'cluster_id'])
        n_cells_per_cluster.loc[
            n_cells_per_cluster[n_cells_per_cluster.cluster_id == 1].index, 'dominant_feature_cluster'] = 'null'
    else:
        hue = False

    if cluster_order is None:  # if cluster_order not provided, sort by original cluster_id
        if sort_by is None:
            order = np.sort(cluster_meta.cluster_id.unique())
            suffix = '_cluster_id_sort'
        elif sort_by == 'cluster_size':
            order = cluster_meta['cluster_id'].value_counts().index.values
            suffix = '_cluster_size_sort'
        else:
            order = np.sort(cluster_meta.cluster_id.unique())
            suffix = '_cluster_id_sort'

    if cluster_order is not None:
        order = cluster_order.copy()
    else:
        order = np.sort(cluster_meta.cluster_id.unique())

    n_clusters = len(order)
    if ax is None:
        if match_height:
            figsize = (1.5, 10)
        else:
            figsize = (6, 5)
        fig, ax = plt.subplots(n_clusters, 3, figsize=figsize, sharey=True, sharex=False)
        ax = ax.ravel()

    i = 0
    # plot percent in each cluster as text
    for c, cluster_id in enumerate(order):
        # each cre line
        for cre, cre_line in enumerate(utils.get_cre_lines()):
            if c == 0:
                ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3], fontsize=14)  # .split(' ')[0])

            cre_data = n_cells_per_cluster[
                (n_cells_per_cluster.cre_line == cre_line) & (n_cells_per_cluster.cluster_id == cluster_id)]
            cre_clusters = np.sort(cre_data.cluster_id.unique())
            try:  # not all clusters have cells in them
                if hue:
                    features = [cre_data[cre_data.cluster_id == cluster_id].dominant_feature_cluster.values[
                                    0] if cluster_id in cre_clusters else 'null' for cluster_id in order]
                    colors = [feature_colors[hue_order.index(feature)] for feature in features]

                    ax[i] = sns.barplot(data=cre_data, x='cre_line', y='percent_cells', color=colors[c], width=0.5,
                                        ax=ax[i])
                else:
                    ax[i] = sns.barplot(data=cre_data, x='cre_line', y='percent_cells', color='gray', width=0.5,
                                        ax=ax[i])
            except:
                pass
            ax[i].set_ylabel('')
            ax[i].set_xlabel('')
            if 'dominant_feature_cluster' in cluster_meta:
                ax[i].set_ylim(0, 32)
                ax[i].set_yticks([0, 25])
                ax[i].set_yticklabels([0, 25], fontsize=10)
            else:
                ax[i].set_ylim(0, 80)
                ax[i].set_yticks([0, 30, 60])
                ax[i].set_yticklabels([0, 30, 60], fontsize=10)

            if c == len(order) - 1:
                ax[i].set_xlabel(utils.convert_cre_line_to_cell_type(cre_line)[:3], fontsize=14)

            # set up ticklabels
            if (cre == 0) & (c == len(order) - 1):
                ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=True,
                                  labelbottom=False, labeltop=False, labelright=False, labelleft=True)
                # ax[i].set_yticks([0, 25])
                # ax[i].set_yticklabels([0, 25], fontsize=14)
            elif cre == 0:
                ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=True,
                                  labelbottom=False, labeltop=False, labelright=False, labelleft=True)
            else:
                ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False,
                                  labelbottom=False, labeltop=False, labelright=False, labelleft=False)
                sns.despine(ax=ax[i], top=True, right=True, left=True, bottom=False, offset=None, trim=False)
                ax[i].set_xticklabels('')

            # label the % cells
            try:  # not all cell types have all clusters
                percent = np.round(cre_data[cre_data.cluster_id == cluster_id].percent_cells.values[0], 1)
                ax[i].text(y=percent + 1, x=0, s=str(percent), fontsize=8, color='gray', ha='center', va='bottom')
            except:
                pass

            i += 1

    ax[int(len(order) / 2) * 3].set_ylabel('Percent of cells in each cluster', ha='center', fontsize=14, va='bottom')
    # ax[0].set_ylabel('Cluster ID')
    # sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)


    if save_dir:
        plt.subplots_adjust(hspace=0.1, wspace=0)
        utils.save_figure(fig, figsize, save_dir, folder,
                          'percent_cells_per_cluster_per_cre_dominant_feature_xaxis'+suffix)

    return ax


def plot_percent_cells_per_cluster_per_cre_as_rows(cluster_meta, cre_line='Slc17a7-IRES2-Cre', save_dir=None,
                                                   familiar_only=True, cluster_order=None, sort_by='cluster_id', folder=None, ax=None,
                                                   size_label_offset=1, size_label_fontsize=10):
    '''
    Plots the percent of cells in each cre line belonging to each cluster as a barplot
    with one axis / row per cre line
    '''
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(cluster_meta, 'cre_line')
    n_cells_per_cluster['percent_cells'] = n_cells_per_cluster.fraction_per_cluster * 100

    if cluster_order is None:
        if sort_by == 'cluster_size':
            cluster_ids = cluster_meta['cluster_id'].value_counts().index.values
        else:
            cluster_ids = np.sort(cluster_meta.cluster_id.unique())
    else:
        cluster_ids = cluster_order

    if cre_line != 'all':
        cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
    else:
        cre_data = n_cells_per_cluster
    if ax is None:
        figsize = (2, 10)
        fig, ax = plt.subplots(len(cluster_ids), 1, figsize=figsize, sharex=False)

    for i, cluster_id in enumerate(cluster_ids):
        cluster_data = cre_data[cre_data.cluster_id == cluster_id]
        ax[i] = sns.barplot(data=cluster_data, x='percent_cells', color='gray', width=0.5, ax=ax[i])

        # percent_cells = np.round(cluster_data.percent_cells.values[0], 1)
        # ax[i].text(s=str(percent_cells)+' %', y=cluster_id, x=0,
        #            va='center', ha='center', fontsize=12)

        ax[i].set_ylabel('')
        ax[i].set_xlabel('')
        ax[i].set_yticklabels([])
        ax[i].set_xticklabels([])

        if i != len(cluster_ids) - 1:
            ax[i].set_xticklabels('')

        if cre_line == 'Sst-IRES-Cre':
            xlims = (0, 29)
        else:
            xlims = (0, 23)

        if familiar_only:
            xlims = (0, 100)

        ax[i].set_xlim(xlims)
        xmin, xmax = ax[i].get_xlim()

        sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=False, offset=None, trim=False)
        ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False,
                          labelbottom=False, labeltop=False, labelright=False, labelleft=False)

        ax[i].axvline(x=0, ymin=0, ymax=1, linestyle='--', color='lightgray', linewidth=1, zorder=0)
        ax[i].axvline(x=10, ymin=0, ymax=1, linestyle='--', color='lightgray', linewidth=1, zorder=0)
        # ax[i].axvline(x=20, ymin=0, ymax=1, linestyle='--', color='lightgray', linewidth=1, zorder=0)

    if 'Sst' in cre_line:
        ax[i].set_xlabel('% of cells', fontsize=14)

    ax[i].tick_params(which='both', bottom=True, top=False, right=False, left=False,
                      labelbottom=True, labeltop=False, labelright=False, labelleft=False)
    # sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=False, offset=None, trim=False)
    if familiar_only:
        ax[i].set_xticks((0, 50, 100))
        ax[i].set_xticklabels((0, 50, 100), fontsize=10)
    else:
        ax[i].set_xticks((0, 10))
        ax[i].set_xticklabels((0, 10), fontsize=10)

    for i, cluster_id in enumerate(cluster_ids):
        cluster_data = cre_data[cre_data.cluster_id == cluster_id]

        percent_cells = np.round(cluster_data.percent_cells.values[0], 1)
        ax[i].text(s=str(percent_cells)+' %', y=0, x=percent_cells+size_label_offset,
                   va='center', ha='left', fontsize=size_label_fontsize)


    if cre_line == 'all':
        ax[0].set_title('% cells per cluster', fontsize=10)
        ax[i].set_xlabel('% of cells', fontsize=10)
    else:
        ax[0].set_title(utils.convert_cre_line_to_cell_type(cre_line).split(' ')[0], fontsize=14)

    ax[0].set_title('Cluster sizes', fontsize=12)
    ax[i].set_xlabel('% Cells', fontsize=12)

    plt.subplots_adjust(wspace=0, hspace=0)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder,
                          'percent_cells_per_cluster_per_cre_as_rows_' + cre_line.split('_')[0])
    return ax

def plot_fraction_cells_per_cluster_per_cre(cluster_meta, col_to_group='cre_line',
                                            cluster_order=None, save_dir=None, folder=None):
    '''
    plots the fraction of cells in each cre line belonging to each cluster as a barplot
    with one axis / row per cre line
    '''
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(cluster_meta, col_to_group)

    figsize = (5, 5)
    fig, ax = plt.subplots(3, 1, figsize=figsize, sharey=True, sharex=True)
    for i, cre_line in enumerate(utils.get_cre_lines()):
        cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
        if cluster_order is not None:
            order = cluster_order.copy()
        else:
            order = np.sort(cluster_meta.cluster_id.unique())
        print(len(cre_data), len(order))
        ax[i] = sns.barplot(data=cre_data, x='cluster_id', order=order, y='fraction_per_cluster',
                            color='gray', width=0.5, ax=ax[i])
        ax[i].set_ylabel('')
        ax[i].set_xlabel('')
        ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line))

    ax[1].set_ylabel('Fraction cells in each cluster')
    ax[i].set_xlabel('Cluster ID')
    sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

    plt.subplots_adjust(hspace=0.5)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'fraction_cells_per_cluster_per_cre')


def plot_fraction_and_number_cells_per_cluster_per_cre(cluster_meta, save_dir=None, folder=None):
    '''
    plots the number and fraction of cells belonging to each cluster within each cre line as a barplot with a twin axis,
    sorted by overall size of clusters within each cre line, with one plot per cre line
    '''
    n_cells_per_cluster = processing.get_fraction_cells_per_cluster_per_group(cluster_meta, col_to_group='cre_line')

    for i, cre_line in enumerate(utils.get_cre_lines()):

        cre_data = n_cells_per_cluster[n_cells_per_cluster.cre_line == cre_line]
        order = cre_data.sort_values(by='fraction_per_cluster', ascending=False).cluster_id.values

        # fraction of cells per cluster
        figsize = (0.5 * len(order), 2)
        fig, ax = plt.subplots(figsize=figsize)
        ax = sns.barplot(data=cre_data, x='cluster_id', order=order, y='fraction_per_cluster', color='gray', width=0.5, ax=ax)
        ax.set_ylabel('Fraction of cells')
        ax.set_xlabel('Cluster ID')

        ax2 = ax.twinx()
        ax2 = sns.barplot(data=cre_data, x='cluster_id', order=order, y='n_cells_cluster', color='gray', width=0.5, ax=ax2)
        ax2.set_ylabel('Number of cells')

        ax.set_title(utils.convert_cre_line_to_cell_type(cre_line))
        sns.despine(fig=fig, top=True, right=False, left=False, bottom=False, offset=None, trim=False)

        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, 'number_and_fraction_cells_per_cluster_' + cre_line.split('-')[0])

def plot_population_averages_for_clusters(multi_session_df, event_type, axes_column, hue_column, cluster_order=None,
                                          session_colors=True, experience_index=None, legend=False,
                                          xlim_seconds=None, interval_sec=1, linewidth=2,
                                          sharey=True, sharex=True, scale_x=False,
                                          ylabel='Calcium events', xlabel='Time (s)', suptitle=None,
                                          save_dir=None, folder=None, suffix='', ax=None):

    if session_colors:
        assert experience_index is None, "session_colors must be False to use experience_index"
        palette = utils.get_experience_level_colors()
    else:
        palette = utils.get_one_experience_level_colors()[experience_index]

    sdf = multi_session_df.copy()
    timestamps = sdf.trace_timestamps.values[0]

    if xlim_seconds is None:
        xlim_seconds = [timestamps[0], timestamps[-1]]
    if event_type == 'omissions':
        omitted = True
        change = False
        scale = 1.2
    elif event_type == 'changes':
        omitted = False
        change = True
        scale = 1.2
    else:
        omitted = False
        change = False
        scale = 1
    if not scale_x:
        scale = 1

    # plot in order of overall cluster size
    if cluster_order is not None:
        cluster_ids = cluster_order
    else:
        cluster_order = sdf['cluster_id'].value_counts().index.values
    # axes_conditions = np.unique(sdf['cluster_id'].values)
    # axes_conditions = np.sort(sdf[axes_column].unique())
    hue_conditions = np.sort(sdf[hue_column].unique())
    n_axes_conditions = len(cluster_order)
    legend_txt = multi_session_df['experience_level'].unique()

    if sharey == True:
        wspace = 0.2
        fig_width = 2 * scale
    else:
        wspace = 0.5
        fig_width = 3.5 * scale

    if ax is None:
        figsize = (fig_width * n_axes_conditions, 1.5)
        fig, ax = plt.subplots(1, n_axes_conditions, figsize=figsize, sharey=sharey, sharex=sharex)
        ax = ax.ravel()
    i = 0
    for a, cluster_id in enumerate(cluster_order):
        try:
            for c, hue in enumerate(hue_conditions):
                cdf = sdf[(sdf['cluster_id'] == cluster_id) & (sdf[hue_column] == hue)]
                traces = cdf.mean_trace.values
                ax[i] = utils.plot_mean_trace(np.asarray(traces), timestamps, ylabel=ylabel, linewidth=linewidth,
                                              legend_label=hue, color=palette[c], interval_sec=interval_sec,
                                              xlim_seconds=xlim_seconds, ax=ax[i])
            ax[i] = utils.plot_flashes_on_trace(ax[i], timestamps, change=change, omitted=omitted, alpha=0.25)
            if omitted:
                omission_color = sns.color_palette()[9]
                ax[i].axvline(x=0, ymin=0, ymax=1, linestyle='--', color=omission_color)
            ax[i].set_xlim(xlim_seconds)
            ax[i].xaxis.set_tick_params(labelsize=14)
            if sharex:
                ax[i].set_xlabel('')
            else:
                ax[i].set_xlabel(xlabel)
            ax[i].set_ylabel('')
            ax[i].set_title('Cluster ' + str(cluster_id))
        except:
            print('no data for', cluster_id, hue)
        i += 1


    # ax[0].set_ylabel(ylabel)
    if sharex:
        x = int(n_axes_conditions/2)-1
        ax[x].set_xlabel(xlabel)
    if legend:
        plt.legend(legend_txt,bbox_to_anchor=(1, 1))
    if suptitle is not None:
        plt.suptitle(suptitle, x=0.52, y=1.3, fontsize=18)
    ax[0].set_ylabel(ylabel)

    if save_dir:
        fig.subplots_adjust(wspace=wspace, hspace=0.75)
        fig_title = 'population_average_' + axes_column + '_' + hue_column + suffix
        utils.save_figure(fig, figsize, save_dir, folder, fig_title)

    return ax


def plot_population_average_response_for_clusters_as_rows(multi_session_df, event_type, cluster_order=None, ax=None):
    '''
    Plot population averages on a specified axis, with annotations for image presentation time
    and scale bars for response magnitude on y and time on x

    multi_session_df must have 'cluster_id' as a column

    '''
    if event_type == 'changes':
        xlim_seconds = [-1, 0.75]
        label_color = sns.color_palette()[0]
        xtra_space = 0.05
    elif event_type == 'omissions':
        xlim_seconds = [-1, 1.5]
        label_color = sns.color_palette()[9]
        xtra_space = 0.6
    else:
        xlim_seconds = [-0.5, 0.75]
        label_color = 'gray'
        xtra_space = 0.05

    tmp = multi_session_df.copy()
    timestamps = tmp.trace_timestamps.values[0]
    axes_column = 'cluster_id'
    hue_column = 'experience_level'

    if cluster_order is not None:
        cluster_ids = cluster_order.copy()
    else:
        cluster_ids = np.sort(multi_session_df.cluster_id.unique())

    if ax is None:
        fig, ax = plt.subplots(len(cluster_ids), 1, figsize=(10, 2))

    ax = plot_population_averages_for_clusters(tmp, event_type, axes_column, hue_column, cluster_order=cluster_order,
                                                        xlim_seconds=xlim_seconds, interval_sec=0.5,
                                                        sharey=False, sharex=False, linewidth=1,
                                                        ylabel='Calcium events', xlabel='Time (s)', suptitle=None,
                                                        ax=ax);

    for i, cluster_id in enumerate(cluster_ids):
        ymin, ymax = ax[i].get_ylim()
        if ymax < 0.01:
            ymax = 0.01
        ax[i].set_ylim(ymin, ymax)
        ax[i].set_xticks((0, 0.5))
        ax[i].set_yticks((0, 0.01))
        ax[i].set_title('')
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        ax[i].set_yticklabels([])
        sns.despine(ax=ax[i], top=True, right=True, left=True, bottom=True)
        ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False,
                          labelbottom=False, labeltop=False, labelright=False, labelleft=False)

        # label y-axis with max value
        ax[i].axvline(x=xlim_seconds[0] - 0.1, ymin=ymin, ymax=0.4, color='k', linewidth=1.3, clip_on=False)
        ax[i].annotate(str(np.round(ymax * 0.4, 3)), xy=(xlim_seconds[0] - 0.15, np.round(ymax / 3, 3)),
                       xycoords='data', xytext=(xlim_seconds[0] - 0.15, np.round(ymax / 3, 3)), ha='right', va='center',
                       fontsize=10, clip_on=False, annotation_clip=False, rotation=90)

    # Label x-axis with time
    xmax = 0.5 / (np.abs(xlim_seconds[0]) + xlim_seconds[1])  # 0.5 / of total time
    y_time = (ymax - ymin) * 0.15
    y_label = -(ymax - ymin) * 0.25
    ax[i].axhline(y=-y_time, xmin=0, xmax=xmax, color='k', linewidth=1.3, clip_on=False)
    ax[i].annotate('0.5 s', xy=(xlim_seconds[0], y_label),
                   xycoords='data', xytext=(xlim_seconds[0] + 0.5, y_label), ha='center', va='top',
                   fontsize=10, clip_on=False, annotation_clip=False)

    # Put arrow and label for image onset
    # ax[0].annotate(event_type[:-1]+' onset', xy=(np.abs(xlim_seconds[0])+xtra_space, 1.35), xycoords=ax[0].get_xaxis_transform(), ha="right", va="top",
    #                         color=label_color, fontsize=10, clip_on=False)
    ax[0].annotate(event_type[:-1], xy=(0.1, 1.35), xycoords=ax[0].get_xaxis_transform(), ha="left",
                   va="top",
                   color=label_color, fontsize=10, clip_on=False)
    ax[0].annotate('', xy=(0.01, 1.35), xycoords=ax[0].get_xaxis_transform(), xytext=(0.01, 0.95), fontsize=8,
                   arrowprops=dict(arrowstyle="<-", color=label_color, lw=1), clip_on=False)

    return ax


def plot_population_averages_for_conditions_multi_row(multi_session_df, data_type, event_type, axes_column,
                                                      hue_column, row_column,
                                                      timestamps=None, xlim_seconds=None, interval_sec=1,
                                                      sharey=False, sharex=False, palette=None,
                                                      ylabel='Response', xlabel='Time (s)', title=None,
                                                      suptitle=None, save_dir=None, folder=None, suffix='', ax=None):

    sns.set_context('notebook', font_scale=1.25, rc={'lines.markeredgewidth': 1})
    if palette is None:
        palette = utils.get_experience_level_colors()

    sdf = multi_session_df.copy()
    if 'trace_timestamps' in sdf.keys():
        timestamps = sdf.trace_timestamps.values[0]
    elif timestamps is not None:
        timestamps = timestamps
    else:
        print('provide timestamps or provide a multi_session_df with a trace_timestamps column')

    if xlim_seconds is None:
        xlim_seconds = [timestamps[0], timestamps[-1]]
    if event_type == 'omissions':
        omitted = True
        change = False
        xlabel = 'Time after omission (s)'
    elif event_type == 'changes':
        omitted = False
        change = True
        xlabel = 'Time after change (s)'
    else:
        omitted = False
        change = False
        xlabel = 'Time (s)'

    row_conditions = np.sort(sdf[row_column].unique())
    axes_conditions = np.sort(sdf[axes_column].unique())
    hue_conditions = np.sort(sdf[hue_column].unique())
    # if there is only one axis condition, set n conditions for plotting to 2 so it can still iterate
    if len(axes_conditions) == 1:
        n_axes_conditions = 2
    else:
        n_axes_conditions = len(axes_conditions)
    n_row_conditions = len(row_conditions)

    if sharey == True:
        wspace = 0.2
        fig_width = 2
    else:
        wspace = 0.6
        fig_width = 3

    figsize = (fig_width * n_axes_conditions, 3 * n_row_conditions)
    fig, ax = plt.subplots(n_row_conditions, n_axes_conditions, figsize=figsize, sharey=sharey, sharex=sharex)
    ax = ax.ravel()
    i = 0
    for r, row in enumerate(row_conditions):
        for a, axis in enumerate(axes_conditions):
            try:
                for c, hue in enumerate(hue_conditions):
                    cdf = sdf[(sdf[axes_column] == axis) & (sdf[hue_column] == hue) & (sdf[row_column] == row)]
                    traces = cdf.mean_trace.values
                    ax[i] = utils.plot_mean_trace(np.asarray(traces), timestamps, ylabel=ylabel,
                                                  legend_label=hue, color=palette[c], interval_sec=interval_sec,
                                                  xlim_seconds=xlim_seconds, ax=ax[i])
                ax[i] = utils.plot_flashes_on_trace(ax[i], timestamps, change=change, omitted=omitted, alpha=0.25)
                if omitted:
                    omission_color = sns.color_palette()[9]
                    ax[i].axvline(x=0, ymin=0, ymax=1, linestyle='--', color=omission_color)
                if title == 'metadata':
                    metadata_string = utils.get_container_metadata_string(
                        utils.get_metadata_for_row_of_multi_session_df(cdf))
                    ax[i].set_title(metadata_string)
                else:
                    if axes_column == 'experience_level':
                        title_colors = utils.get_experience_level_colors()
                        ax[i].set_title(axis, color=title_colors[i], fontsize=20)
                    else:
                        ax[i].set_title(axis)
                if title:  # overwrite title if one is provided
                    ax[i].set_title(title)
                ax[i].set_xlim(xlim_seconds)
                ax[i].set_xlabel(xlabel)
                if sharey:
                    ax[i].set_ylabel('')
                else:
                    ax[i].set_ylabel(ylabel)
                if sharex:
                    ax[i].set_xlabel('')
                else:
                    ax[i].set_xlabel(xlabel)

                # ### specific to cluster plots, comment for all else
                # n_cre = len(sdf[(sdf[axes_column] == axis)].cell_specimen_id.unique())
                # n_cluster = len(cdf.cell_specimen_id.unique())
                # fraction = str(int(n_cluster/float(n_cre)* 100))
                # if axes_column == 'cluster_id':
                #     ax[i].set_title('cluster '+str(row+1)+' ('+fraction+'%)')
                # if row_column == 'cluster_id':
                #     ax[i].set_title('cluster '+str(row+1)+' ('+fraction+'%)')

                if axes_column == 'cluster_id':
                    ax[i].set_title('Cluster ' + str(row + 1))
                if row_column == 'cluster_id':
                    ax[i].set_title('Cluster ' + str(row + 1))
            except:
                print('no data for', axis, hue)
            i += 1

        if axes_column == 'cre_line':
            # ax[0].set_title('Excitatory\ncluster 1'+' ('+fraction+'%)')
            # ax[1].set_title('Sst\ncluster 1'+' ('+fraction+'%)')
            # ax[2].set_title('Vip\ncluster 1'+' ('+fraction+'%)')

            ax[0].set_title('Excitatory\ncluster 1')
            ax[1].set_title('Sst\ncluster 1')
            ax[2].set_title('Vip\ncluster 1')

        if sharey:
            for x in np.arange(0, i)[::n_axes_conditions]:
                ax[x].set_ylabel(ylabel)
        if sharex:
            for x in np.arange(n_row_conditions, n_row_conditions + n_axes_conditions + 1):
                ax[x].set_ylabel(xlabel)
                # ax[0].legend(loc='upper right', fontsize='x-small') # title='passive', title_fontsize='xx-small')

    if suptitle is not None:
        plt.suptitle(suptitle, x=0.52, y=1.04, fontsize=18)
    fig.subplots_adjust(wspace=wspace, hspace=0.75)
    if save_dir:
        fig_title = 'population_average_' + axes_column + '_' + row_column + '_' + hue_column + suffix
        utils.save_figure(fig, figsize, save_dir, folder, fig_title)

    return ax

def plot_population_averages_for_clusters_grid(multi_session_df, event_type, axes_column, hue_column,
                                               xlim_seconds=None, interval_sec=1,
                                               sharey=False, sharex=False,
                                               ylabel='response', xlabel='time (s)', suptitle=None,
                                               save_dir=None, folder=None, suffix='', ax=None):

    palette = utils.get_experience_level_colors()

    sdf = multi_session_df.copy()
    timestamps = sdf.trace_timestamps.values[0]

    if xlim_seconds is None:
        xlim_seconds = [timestamps[0], timestamps[-1]]
    if event_type == 'omissions':
        omitted = True
        change = False
    elif event_type == 'changes':
        omitted = False
        change = True
    else:
        omitted = False
        change = False

    axes_conditions = np.sort(sdf[axes_column].unique())
    hue_conditions = np.sort(sdf[hue_column].unique())
    n_axes_conditions = len(axes_conditions)

    figsize = (10, 8)
    fig, ax = plt.subplots(3, 4, figsize=figsize, sharey=sharey, sharex=sharex)
    ax = ax.ravel()
    i = 0
    for a, axis in enumerate(axes_conditions):
        try:
            for c, hue in enumerate(hue_conditions):
                cdf = sdf[(sdf[axes_column] == axis) & (sdf[hue_column] == hue)]
                traces = cdf.mean_trace.values
                ax[i] = utils.plot_mean_trace(np.asarray(traces), timestamps, ylabel=ylabel,
                                              legend_label=hue, color=palette[c], interval_sec=interval_sec,
                                              xlim_seconds=xlim_seconds, ax=ax[i])
            ax[i] = utils.plot_flashes_on_trace(ax[i], timestamps, change=change, omitted=omitted, alpha=0.25)
            if omitted:
                omission_color = sns.color_palette()[9]
                ax[i].axvline(x=0, ymin=0, ymax=1, linestyle='--', color=omission_color)
            ax[i].set_xlim(xlim_seconds)
            ax[i].set_xlabel('')
            ax[i].set_ylabel('')
            ax[i].set_title('Cluster ' + str(axis))
        except:
            print('no data for', axis, hue)
        i += 1
    for x in range(0, 12, 4):
        ax[x].set_ylabel('Response')
    for x in range(8, 12):
        ax[x].set_xlabel('Time (sec)')
    if suptitle is not None:
        plt.suptitle(suptitle, x=0.52, y=1.04)
    fig.subplots_adjust(wspace=0.2, hspace=0.4)
    if save_dir:
        fig_title = 'population_average_grid_' + axes_column + '_' + hue_column + suffix
        utils.save_figure(fig, figsize, save_dir, folder, fig_title)

    return ax


def plot_population_average_response_for_clusters_as_rows_all_response_types(image_mdf, change_mdf, omission_mdf, cell_type='all',
                                                                             suptitle=None, cluster_order=None,
                                                                             familiar_only=False, suffix='', save_dir=None, ax=None,
                                                                             scalebar_y_shift=0.0, show_response_labels=True,
                                                                             response_panel_title=None,
                                                                             apply_peak_threshold=False, peak_scope='trace', data_type='events'):
    '''
    Plot population averages for each cluster, with separate columns for images, changes, and omissions
    will use same ymax for all columns of each row
    add annotations for image presentation times on top row
    and scale bars for response magnitude on y and time on x

    multi_session_dfs must have 'cluster_id' as a column

    apply_peak_threshold: if True, drop peak-outlier cells globally (per-cell, across the three
        response dfs) using the data_type-specific threshold from utils.get_peak_threshold.
    '''

    if apply_peak_threshold:
        image_mdf, change_mdf, omission_mdf = utils.drop_peak_outliers_across(
            [image_mdf, change_mdf, omission_mdf], data_type=data_type, scope=peak_scope)

    tmp = image_mdf.copy()
    timestamps = tmp.trace_timestamps.values[0]
    if familiar_only:
        experience_level_colors = sns.color_palette('Blues', 3)
    else:
        experience_level_colors = utils.get_experience_level_colors()
    ylabel = 'Calcium events'
    axes_column = 'cluster_id'
    hue_column = 'experience_level'
    axes_conditions = np.sort(tmp[axes_column].unique())
    hue_conditions = np.sort(tmp[hue_column].unique())


    # experience_levels = utils.get_experience_levels()
    # experience_level_colors = utils.get_experience_level_colors()
    # mdf_for_trace_type = {"images": image_mdf, "omissions": omission_mdf,
    #                     "changes": change_mdf}
    # flash_flags    = {"images": (False, False), "omissions": (True, False),
    #                     "changes": (False, True)}
    # time_windows   = {"images": [-0.5, 0.75], "omissions": [-1, 1.5],
    #                     "changes": [-1, 0.75]}
    # ref = image_mdf.drop_duplicates('cell_specimen_id')
    # total_per_ct = ref.groupby('cell_type').size().to_dict()
    # print(total_per_ct)

    image_xlim = [-0.5, 0.75]
    change_xlim = [-1, 0.75]
    omission_xlim = [-1, 1.5]

    if cluster_order is not None:
        cluster_ids = cluster_order
    else:
        cluster_ids = np.sort(image_mdf.cluster_id.unique())

    if ax is None:
        figsize = (4, 10)
        fig, ax = plt.subplots(len(cluster_ids), 3, figsize=figsize,
                               sharey='row', sharex=False, gridspec_kw={'width_ratios':[1, 1.25, 1.25]})
        ax = ax.ravel()
        
    for x, cluster_id in enumerate(cluster_ids):
        i = (x * 3)

        # trace_type = 'images'
        # mdf = mdf_for_trace_type.get(trace_type)

        # drew = _draw_trace_panel(
        #         ax[i], mdf, cluster_id, cell_type,
        #         trace_type, experience_levels, experience_level_colors, flash_flags, time_windows,
        #         ref, total_per_ct, linewidth=1,
        #         show_row_label=False,
        #     )
        
        # for a, axis in enumerate(axes_conditions):
        for c, hue in enumerate(hue_conditions):

            cdf = image_mdf[(image_mdf['cluster_id'] == cluster_id) & (image_mdf[hue_column] == hue)]
            traces = cdf.mean_trace.values
            traces = np.vstack(traces)
            if len(traces) == 0:
                continue
            timestamps = cdf.trace_timestamps.values[0]
            ax[i] = utils.plot_mean_trace(traces, timestamps, ylabel=ylabel, linewidth=1,
                                          legend_label=hue, color=experience_level_colors[c], interval_sec=0.5,
                                          xlim_seconds=image_xlim, ax=ax[i])
            ax[i].set_xlim(image_xlim)

        ax[i] = utils.plot_flashes_on_trace(ax[i], timestamps, change=False, omitted=False, alpha=0.25)

        if x == 0 and show_response_labels:
            # plot response type on top row
            ax[i].annotate('image', xy=(0.1, 1.35), xycoords=ax[i].get_xaxis_transform(), ha='left',
                           va='top', color='gray', fontsize=10, clip_on=False)
            ax[i].annotate('', xy=(0.01, 1.35), xycoords=ax[i].get_xaxis_transform(), xytext=(0.01, 0.95), fontsize=8,
                           arrowprops=dict(arrowstyle="<-", color='gray', lw=1), clip_on=False)
        # ax[i].set_xlim(image_xlim)

        i = (x * 3) + 1
        # for a, axis in enumerate(axes_conditions):
        for c, hue in enumerate(hue_conditions):
            cdf = change_mdf[(change_mdf['cluster_id'] == cluster_id) & (change_mdf[hue_column] == hue)]
            traces = cdf.mean_trace.values
            traces = np.vstack(traces)
            if len(traces) == 0:
                continue
            timestamps = cdf.trace_timestamps.values[0]
            # xlim_seconds=[-1, 0.75]
            ax[i] = utils.plot_mean_trace(np.asarray(traces), timestamps, ylabel=ylabel, linewidth=1,
                                          legend_label=hue, color=experience_level_colors[c], interval_sec=0.5,
                                          xlim_seconds=change_xlim, ax=ax[i])
            # ax[i].set_xlim(change_xlim)
        ax[i] = utils.plot_flashes_on_trace(ax[i], timestamps, change=True, omitted=False, alpha=0.25)
        if x == 0 and show_response_labels:
            # plot response type on top row
            ax[i].annotate('change', xy=(0.1, 1.35), xycoords=ax[i].get_xaxis_transform(), ha='left',
                           va='top', color=sns.color_palette()[0], fontsize=10, clip_on=False)
            ax[i].annotate('', xy=(0.01, 1.35), xycoords=ax[i].get_xaxis_transform(), xytext=(0.01, 0.95), fontsize=8,
                           arrowprops=dict(arrowstyle="<-", color=sns.color_palette()[0], lw=1), clip_on=False)
        # ax[i].set_xlim(change_xlim)

        i = (x * 3) + 2
        # for a, axis in enumerate(axes_conditions):
        for c, hue in enumerate(hue_conditions):
            cdf = omission_mdf[(omission_mdf['cluster_id'] == cluster_id) & (omission_mdf[hue_column] == hue)]
            traces = cdf.mean_trace.values
            traces = np.vstack(traces)
            if len(traces) == 0:
                continue
            timestamps = cdf.trace_timestamps.values[0]
            # xlim_seconds=[-1, 1.5]
            ax[i] = utils.plot_mean_trace(np.asarray(traces), timestamps, ylabel=ylabel, linewidth=1,
                                          legend_label=hue, color=experience_level_colors[c], interval_sec=0.5,
                                          xlim_seconds=omission_xlim, ax=ax[i])
            # ax[i].set_xlim(omission_xlim)
        ax[i] = utils.plot_flashes_on_trace(ax[i], timestamps, change=False, omitted=True, alpha=0.25)
        if x == 0 and show_response_labels:
            # plot response type on top row
            ax[i].annotate('omission', xy=(0.12, 1.35), xycoords=ax[i].get_xaxis_transform(), ha='left',
                           va='top', color=sns.color_palette()[9], fontsize=10, clip_on=False)
            ax[i].annotate('', xy=(0.01, 1.35), xycoords=ax[i].get_xaxis_transform(), xytext=(0.01, 0.95), fontsize=8,
                           arrowprops=dict(arrowstyle="<-", color=sns.color_palette()[9], lw=1), clip_on=False)
        # ax[i].set_xlim(omission_xlim)

    n_panels = len(cluster_ids) * 3
    for i in range(n_panels):
        ymin, ymax = ax[i].get_ylim()
        if ymax < 0.005:
            ymax = 0.005
        ax[i].set_ylim(ymin, ymax)
        ax[i].set_xticks((0, 0.5))
        ax[i].set_yticks((0, 0.01))
        ax[i].set_title('')
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        ax[i].set_yticklabels([])
        sns.despine(ax=ax[i], top=True, right=True, left=True, bottom=True)
        ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False,
                          labelbottom=False, labeltop=False, labelright=False, labelleft=False)

        # for the first column of each row
        if i in np.arange(0, n_panels)[::3]:
            # label y-axis with max value
            ax[i].axvline(x=image_xlim[0] - 0.1, ymin=ymin, ymax=0.4, color='k', linewidth=1.3, clip_on=False)
            ax[i].annotate(str(np.round(ymax * 0.4, 3)), xy=(image_xlim[0] - 0.15, np.round(ymax / 3, 3)),
                           xycoords='data', xytext=(image_xlim[0] - 0.15, np.round(ymax / 3, 3)), ha='right',
                           va='center',
                           fontsize=8, clip_on=False, annotation_clip=False, rotation=90)

    # panel-D title over the center (change) column of the top row (added after the
    # tick-clearing loop so set_title('') above doesn't wipe it)
    if response_panel_title is not None:
        ax[1].set_title(response_panel_title, fontsize=14, pad=6)

    # label Clusters IDs on y axis
    for x, cluster_id in enumerate(cluster_ids):
        i = (x * 3) + 2
        ymin, ymax = ax[i].get_ylim()

        # ax[i].annotate('Cluster '+str(cluster_id), xy=(image_xlim[0] - 0.5, np.round(ymax / 2, 3)),
        ax[i].annotate(str(cluster_id), xy=(image_xlim[1] + 1.1, np.round(ymax / 2, 3)),
                       xycoords='data', xytext=(image_xlim[1] + 1.21, np.round(ymax / 2, 3)), ha='left',
                       va='center', fontsize=14, clip_on=False, annotation_clip=False, rotation=0)
        # ax[i].set_ylabel('Cluster ' + str(cluster_id), fontsize=10, ha='center', va='bottom')

    # Label x-axis with  on bottom row.  scalebar_y_shift lowers BOTH the scale-bar
    # line (-y_time) and the '0.5 s' label (y_label) together (fraction of the y-range).
    # images
    i = n_panels - 3
    ymin, ymax = ax[i].get_ylim()
    xlim_seconds = image_xlim
    xmax = 0.5 / (np.abs(xlim_seconds[0]) + xlim_seconds[1])  # 0.5 / of total time
    y_time = (ymax - ymin) * (0.15 + scalebar_y_shift)
    y_label = -(ymax - ymin) * (0.25 + scalebar_y_shift)
    ax[i].axhline(y=-y_time, xmin=0, xmax=xmax, color='k', linewidth=1.3, clip_on=False)
    ax[i].annotate('0.5 s', xy=(xlim_seconds[0], y_label),
                   xycoords='data', xytext=(xlim_seconds[0] + 0.5, y_label), ha='center', va='top',
                   fontsize=8, clip_on=False, annotation_clip=False)

    # changes
    i = n_panels - 2
    xlim_seconds = change_xlim
    xmax = 0.5 / (np.abs(xlim_seconds[0]) + xlim_seconds[1])  # 0.5 / of total time
    y_time = (ymax - ymin) * (0.15 + scalebar_y_shift)
    y_label = -(ymax - ymin) * (0.25 + scalebar_y_shift)
    ax[i].axhline(y=-y_time, xmin=0, xmax=xmax, color='k', linewidth=1.3, clip_on=False)
    ax[i].annotate('0.5 s', xy=(xlim_seconds[0], y_label),
                   xycoords='data', xytext=(xlim_seconds[0] + 0.5, y_label), ha='center', va='top',
                   fontsize=8, clip_on=False, annotation_clip=False)

    # omissions
    # images
    i = n_panels - 1
    xlim_seconds = omission_xlim
    xmax = 0.5 / (np.abs(xlim_seconds[0]) + xlim_seconds[1])  # 0.5 / of total time
    y_time = (ymax - ymin) * (0.15 + scalebar_y_shift)
    y_label = -(ymax - ymin) * (0.25 + scalebar_y_shift)
    ax[i].axhline(y=-y_time, xmin=0, xmax=xmax, color='k', linewidth=1.3, clip_on=False)
    ax[i].annotate('0.5 s', xy=(xlim_seconds[0], y_label),
                   xycoords='data', xytext=(xlim_seconds[0] + 0.5, y_label), ha='center', va='top',
                   fontsize=8, clip_on=False, annotation_clip=False)

    # changes

    plt.subplots_adjust(wspace=0.4)
    if suptitle is not None:
        plt.suptitle(suptitle, x=0.5, y=0.93, fontsize=14)

    if save_dir:
        fig_title = 'population_average_as_rows_all_response_types_'+suffix
        utils.save_figure(fig, figsize, save_dir, 'cluster_properties', fig_title)


    return ax


def plot_population_average_response_for_clusters_as_rows_split(multi_session_df, event_type, cluster_order=None,
                                                                with_pre_change=True, ax=None, save_dir=None, suffix='',
                                                                cluster_id_fontsize=14, fill_alpha=0.25,
                                                                cluster_id_xoffset=0.9, arrow_label_fontsize=10,
                                                                apply_peak_threshold=False, peak_scope='trace', data_type='events'):
    '''
    Plot population averages on a specified axis, with each experience level as its own column
    add annotations for image presentation time
    and scale bars for response magnitude on y and time on x

    multi_session_df must have 'cluster_id' as a column

    apply_peak_threshold: if True, drop peak-outlier cells globally (per-cell) using the
        data_type-specific threshold from utils.get_peak_threshold.
    '''
    if apply_peak_threshold:
        multi_session_df = utils.drop_peak_outliers(multi_session_df, data_type=data_type, scope=peak_scope)
    if event_type == 'changes':
        if with_pre_change:
            xlim_seconds = [-1, 0.75]
            col_size = 1
            suffix = suffix + '_pre_change'
        else:
            xlim_seconds = [-0.5, 0.75]
            col_size = 0.8
        label_color = sns.color_palette()[0]
        omitted = False
        change = True
    elif event_type == 'omissions':
        xlim_seconds = [-1, 1.5]
        label_color = sns.color_palette()[9]
        omitted = True
        change = False
        col_size = 1.1
    else:
        xlim_seconds = [-0.5, 0.75]
        label_color = 'gray'
        omitted = False
        change = False
        col_size = 0.8

    # row_width = xlim_seconds[1]+np.abs(xlim_seconds[0])

    tmp = multi_session_df.copy()
    timestamps = tmp.trace_timestamps.values[0]
    experience_level_colors = utils.get_experience_level_colors()
    axes_column = 'cluster_id'
    hue_column = 'experience_level'
    # axes_conditions = np.sort(tmp[axes_column].unique())
    hue_conditions = np.sort(tmp[hue_column].unique())

    if cluster_order is not None:
        cluster_ids = cluster_order
    else:
        cluster_ids = np.sort(multi_session_df.cluster_id.unique())

    if ax is None:
        figsize = (3*col_size, 10)
        fig, ax = plt.subplots(len(cluster_ids), 3, figsize=figsize, sharey='row', sharex=True)
        ax = ax.ravel()
        own_fig = True
    else:
        own_fig = False

    i = 0
    for a, cluster_id in enumerate(cluster_ids):
        for c, hue in enumerate(hue_conditions):
            cdf = tmp[(tmp['cluster_id'] == cluster_id) & (tmp[hue_column] == hue)]
            traces = cdf.mean_trace.values
            ax[i] = utils.plot_mean_trace(np.asarray(traces), timestamps, ylabel='Calcium events',
                                          legend_label=hue, color=experience_level_colors[c], interval_sec=0.5,
                                          xlim_seconds=xlim_seconds, alpha=fill_alpha, ax=ax[i])
            ax[i] = utils.plot_flashes_on_trace(ax[i], timestamps, change=change, omitted=omitted, alpha=0.15)

            if a == 0: # label top row with experience level
                print(hue)
                ax[i].set_title(hue, fontsize=12, color=experience_level_colors[c])
            else:
                ax[i].set_title('')

            i += 1

    n_panels = len(cluster_ids) * 3
    for i in range(n_panels):
        ymin, ymax = ax[i].get_ylim()
        if ymax < 0.01:
            ymax = 0.01
        ymax = ymax * 1.2
        ax[i].set_ylim(ymin, ymax)
        ax[i].set_xticks((0, 0.5))
        ax[i].set_yticks((0, 0.01))
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        ax[i].set_yticklabels([])
        sns.despine(ax=ax[i], top=True, right=True, left=True, bottom=True)
        ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False,
                          labelbottom=False, labeltop=False, labelright=False, labelleft=False)

        # for the first column of each row
        if i in np.arange(0, n_panels)[::3]:
            # label y-axis with max value
            ax[i].axvline(x=xlim_seconds[0] - 0.2, ymin=ymin, ymax=0.4, color='k', linewidth=1.3, clip_on=False)
            ax[i].annotate(str(np.round(ymax * 0.4, 3)), xy=(xlim_seconds[0] - 0.25, np.round(ymax / 3, 3)),
                           xycoords='data', xytext=(xlim_seconds[0] - 0.25, np.round(ymax / 3, 3)), ha='right', va='center',
                           fontsize=8, clip_on=False, annotation_clip=False, rotation=90)

    # Label x-axis with time
    # for i in range(n_panels - 3, n_panels):
    i = n_panels-3
    xmax = 0.5 / (np.abs(xlim_seconds[0]) + xlim_seconds[1])  # 0.5 / of total time
    y_time = (ymax - ymin) * 0.15
    y_label = -(ymax - ymin) * 0.25
    ax[i].axhline(y=-y_time, xmin=0, xmax=xmax, color='k', linewidth=1.3, clip_on=False)
    ax[i].annotate('0.5 s', xy=(xlim_seconds[0]-0.1, y_label),
                   xycoords='data', xytext=(xlim_seconds[0]-0.1 + 0.5, y_label), ha='center', va='top',
                   fontsize=8, clip_on=False, annotation_clip=False)

    # Put arrow and label for image change or omission on bottom row
    i = n_panels - 2
    if event_type != 'images':
        label = 'image '+event_type[:-1]
    else:
        label = 'image onset'
    ax[i].annotate(label, xy=(0.2, -0.2), xycoords=ax[i].get_xaxis_transform(), ha="left",
                   va="top", color=label_color, fontsize=arrow_label_fontsize, clip_on=False)
    ax[i].annotate('', xy=(0.01, -0.4), xycoords=ax[i].get_xaxis_transform(), xytext=(0.01, 0), fontsize=8,
                   arrowprops=dict(arrowstyle="<-", color=label_color, lw=1), clip_on=False)

    # label Clusters IDs on y axis
    for x, cluster_id in enumerate(cluster_ids):
        i = (x * 3)
        ymin, ymax = ax[i].get_ylim()
        ax[i].annotate(str(cluster_id), xy=(xlim_seconds[0] - cluster_id_xoffset, np.round(ymax / 2, 3)),
                       xycoords='data', xytext=(xlim_seconds[0] - cluster_id_xoffset, np.round(ymax / 2, 3)), ha='right',
                       va='center', fontsize=cluster_id_fontsize, clip_on=False, annotation_clip=False, rotation=0)


    if own_fig:
        plt.subplots_adjust(hspace=0)
    if save_dir:
        fig_title = 'population_average_as_cols_' + event_type + suffix
        utils.save_figure(fig, figsize, save_dir, 'cluster_properties', fig_title)
    return ax


def _plot_cluster_depth_column_as_rows(cluster_meta, cre_line, cluster_order, ax,
                                       location='binned_depth', metric='fraction_cells_location',
                                       show_legend=False, top_title=None, legend_title='Depth (µm)',
                                       legend_bbox=(1.15, 1.3), legend_bbox_transform=None):
    '''
    Plot one cluster's depth distribution per row (ax[i] for cluster_order[i]), so the depth column
    shares the same dim=(n_clusters,1) grid as the cluster heatmaps and every cluster lands on the
    same row across panels. Horizontal bars: y=depth bin (shallow at top), x=fraction of cells.
    Marks clusters whose depth distribution differs from chance (bh_significant) with a '*'.
    '''
    n_cells_table = processing.get_cluster_proportion_stats_for_locations(cluster_meta, location=location)
    n_cells_table = n_cells_table.reset_index()
    cre_data = n_cells_table[n_cells_table.cre_line == cre_line] if cre_line != 'all' else n_cells_table
    cre_data = cre_data.copy()
    cre_data['percent_cells'] = cre_data[metric] * 100        # plot % (matches panel C '% Cells')
    pmetric = 'percent_cells'
    hue_order = np.sort(cre_data[location].unique())          # binned_depth ascending -> shallow at top
    palette = sns.color_palette('gray', len(hue_order))
    xmax = (cre_data[pmetric].max() * 1.18) if len(cre_data) else 1.0

    n = len(cluster_order)
    for i, cluster_id in enumerate(cluster_order):
        d = cre_data[cre_data.cluster_id == cluster_id]
        sns.barplot(data=d, y=location, x=pmetric, order=hue_order, orient='h',
                    hue=location, hue_order=hue_order, palette=palette, legend=False,
                    width=0.8, ax=ax[i])
        ax[i].set_xlim(0, xmax)
        ax[i].set_ylabel('')
        ax[i].set_xlabel('')
        ax[i].set_yticks([])
        # pad the category axis so the bar group doesn't fill the whole row -> visual gap
        # between clusters while keeping hspace=0 (rows stay aligned with panel C)
        _y0, _y1 = ax[i].get_ylim()
        _lo, _hi = min(_y0, _y1), max(_y0, _y1)
        _pad = (_hi - _lo) * 0.18
        ax[i].set_ylim((_hi + _pad, _lo - _pad) if _y0 > _y1 else (_lo - _pad, _hi + _pad))
        sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=False)
        # significance '*' just right of the tallest (max %) depth bar for this cluster
        if 'bh_significant' in d.columns and d['bh_significant'].any():
            vals = d.set_index(location)[pmetric].reindex(hue_order).values
            if np.isfinite(vals).any():
                jmax = int(np.nanargmax(vals))
                y_center = (len(hue_order) - 1) / 2.0   # vertically centered between the middle bins
                ax[i].text(vals[jmax] + xmax * 0.02, y_center, '*', ha='left', va='center',
                           fontsize=18, color=sns.color_palette()[3], clip_on=False)
        # hide tick marks AND labels on every row except the bottom one
        # (NB: don't set_xticklabels([]) -- with sharex=True that blanks the bottom row too)
        if i != n - 1:
            ax[i].tick_params(bottom=False, labelbottom=False)
    ax[n - 1].set_xlabel('% Cells', fontsize=12)
    ax[n - 1].tick_params(axis='x', labelsize=10)   # match panel C xticklabel size
    if top_title is not None:
        ax[0].set_title(top_title, fontsize=12)

    if show_legend:
        import matplotlib.patches as mpatches
        handles = [mpatches.Patch(facecolor=palette[j], edgecolor='none', label=str(hue_order[j]))
                   for j in range(len(hue_order))]
        ax[0].legend(handles=handles, title=legend_title, loc='upper left',
                     bbox_to_anchor=legend_bbox, bbox_transform=legend_bbox_transform,
                     fontsize=11, title_fontsize=11, frameon=False)
    return ax


def plot_cluster_properties_combined(cluster_meta, feature_matrix, cre_line,
                                     image_mdf, change_mdf, omission_mdf, familiar_only=False,
                                     sort_by=None, cluster_order=None, save_dir=None, folder=None,
                                     add_depth=True, show_suptitle=True, scalebar_y_shift=0.0,
                                     show_response_labels=True, response_panel_title=None,
                                     depth_top_title=None, add_area=False, area_top_title=None,
                                     percent_cells_by_feature=False,
                                     percent_cells_xspan=(0.434, 0.55),
                                     heatmap_xspan=(0, 0.27), means_xspan=(0.334, 0.389),
                                     response_xspan=(0.569, 0.85), response_wspace=0.4,
                                     heatmap_ylabel_x=-2,
                                     apply_peak_threshold=True, peak_scope='trace', data_type='events'):
    '''
    Plots cluster heatmap, % cells per cluster, cluster average heatmaps, population averages,
    and (add_depth) a per-cluster depth-distribution column on the right, all sharing the same
    cluster rows so a given cluster is the same row across every panel.
    apply_peak_threshold: if True, additionally drop peak-outlier cells globally (per-cell, across
        the three response dfs) using the data_type-specific threshold from utils.get_peak_threshold.
    '''

    suffix = ''

    
    # Limit to cre line
    if cre_line != 'all':
        cre_csids = cluster_meta[cluster_meta.cre_line == cre_line].index.values
        cluster_meta = cluster_meta.loc[cre_csids]
        feature_matrix = feature_matrix.loc[cre_csids]
        image_mdf = image_mdf[image_mdf.cell_specimen_id.isin(cre_csids)]
        change_mdf = change_mdf[change_mdf.cell_specimen_id.isin(cre_csids)]
        omission_mdf = omission_mdf[omission_mdf.cell_specimen_id.isin(cre_csids)]
        cell_type = utils.convert_cre_line_to_cell_type(cre_line)
        cluster_meta_copy = cluster_meta.copy()
    else:
        cluster_meta_copy = cluster_meta.copy()
        cluster_meta_copy['cre_line'] = 'all'
        cell_type = 'all'

    # # remove outliers for plotting clarity
    # threshold_percentile = 99.8
    # image_mdf, image_outliers = processing.remove_outliers(image_mdf, threshold_percentile)
    # change_mdf, change_outliers = processing.remove_outliers(change_mdf, threshold_percentile)
    # omission_mdf, omission_outliers = processing.remove_outliers(omission_mdf, threshold_percentile)

    if apply_peak_threshold:
        image_mdf, change_mdf, omission_mdf = utils.drop_peak_outliers_across(
            [image_mdf, change_mdf, omission_mdf], data_type=data_type, scope=peak_scope)

    if cluster_order is None:  # if cluster_order not provided, sort by original cluster_id
        if sort_by is None:
            cluster_order = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
            suffix = '_cluster_id_sort'
        elif sort_by == 'cluster_size':
            cluster_counts = cluster_meta_copy['cluster_id'].value_counts()
            cluster_order = cluster_counts[cluster_counts>9].index.values
            suffix = suffix + '_cluster_size_sort'
        else:
            cluster_order = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
            suffix = '_cluster_id_sort'

    cluster_ids = cluster_order
    n_clusters = len(cluster_ids)
    print(n_clusters)

    figsize = [18, n_clusters*0.9]
    # area column (F) sits right of the depth column (E). Widen the figure and pin the
    # subplot region to the same inches as the 18-in default, so A-E don't move.
    AREA_GAP_IN, AREA_W_IN, AREA_RIGHT_MARGIN_IN = 0.5, 0.9, 1.5
    if add_area:
        _left_in, _right_in = 0.125 * 18, 0.9 * 18      # default subplotpars of the 18-in figure
        _depth_x1_in = _left_in + 0.99 * (_right_in - _left_in)   # depth xspan right edge
        figsize[0] = _depth_x1_in + AREA_GAP_IN + AREA_W_IN + AREA_RIGHT_MARGIN_IN
    fig = plt.figure(figsize=figsize, facecolor='white')
    if add_area:
        fig.subplots_adjust(left=_left_in / figsize[0], right=_right_in / figsize[0])

    if familiar_only:
        # coding scores per cluster
        ax = utils.placeAxesOnGrid(fig, dim=(n_clusters, 1), xspan=heatmap_xspan, yspan=(0, 1), sharex=True, wspace=0,
                                   hspace=0)
        ax = plot_coding_score_heatmap_matched(cluster_meta_copy, feature_matrix, cluster_order=cluster_order,
                                               session_colors=False, experience_index=0, title='', ax=ax,
                                               cluster_id_label_x=heatmap_ylabel_x)
        # plot average coding scores
        ax = utils.placeAxesOnGrid(fig, dim=(n_clusters, 1), xspan=means_xspan, yspan=(0, 1), sharex=True, sharey=True,
                                   wspace=0, hspace=0.2)
        ax = plot_mean_cluster_heatmaps_remapped(feature_matrix, cluster_meta_copy, fontsize=9,
                                                 cluster_order=cluster_order, sort_by=None,
                                                 session_colors=False, experience_index=0,
                                                 annotate=True,
                                                 abbreviate_features=True, plot_as_rows=True, ax=ax)
    else:
        # coding scores per cluster
        ax = utils.placeAxesOnGrid(fig, dim=(n_clusters, 1), xspan=(0, 0.27), yspan=(0, 1), sharex=True, wspace=0, hspace=0)
        ax = plot_coding_score_heatmap_matched(cluster_meta_copy, feature_matrix, cluster_order=cluster_order,
                                                        session_colors=True, experience_index=None, title='', ax=ax)

        # plot average coding scores
        ax = utils.placeAxesOnGrid(fig, dim=(n_clusters, 1), xspan=means_xspan, yspan=(0, 1), sharex=True, sharey=True,
                                   wspace=0, hspace=0.2)
        ax = plot_mean_cluster_heatmaps_remapped(feature_matrix, cluster_meta_copy, fontsize=9,
                                                 cluster_order=cluster_order, sort_by=None,
                                                 abbreviate_features=True, plot_as_rows=True, ax=ax)


    # percent cells for each cluster
    if percent_cells_by_feature:
        # Exc/Sst/Vip bars per cluster (one sub-axis per cre line), colored by dominant feature.
        # Needs a (n_clusters, 3) grid because the function indexes ax[i] for n_clusters*3 axes.
        ax = utils.placeAxesOnGrid(fig, dim=(n_clusters, 3), xspan=percent_cells_xspan, yspan=(0, 1),
                                   sharex=False, sharey=False, wspace=0, hspace=0)
        ax = np.asarray(ax).ravel()
        # NB: use the original cluster_meta (real cre_line values); cluster_meta_copy
        # has cre_line overwritten to 'all' when cre_line='all', which would empty the
        # per-cre (Exc/Sst/Vip) breakdown this function draws.
        ax = plot_percent_cells_per_cluster_per_cre_dominant_feature_xaxis(
            cluster_meta, col_to_group='cre_line', match_height=True,
            cluster_order=cluster_order, sort_by=None, ax=ax)
    else:
        ax = utils.placeAxesOnGrid(fig, dim=(n_clusters, 1), xspan=(0.434, 0.506), yspan=(0, 1), sharex=False, wspace=0,
                                   hspace=0)
        ax = plot_percent_cells_per_cluster_per_cre_as_rows(cluster_meta_copy, cre_line=cre_line, familiar_only=familiar_only,
                                                            cluster_order=cluster_order, sort_by=None, ax=ax)

    ax = utils.placeAxesOnGrid(fig, dim=(n_clusters, 3), xspan=response_xspan, yspan=(0, 1), sharey='row',
                               wspace=response_wspace, hspace=0.2, width_ratios=[0.8, 1.25, 1.25])
    ax = np.asarray(ax).ravel()
    ax = plot_population_average_response_for_clusters_as_rows_all_response_types(image_mdf,
                                                                           change_mdf,
                                                                           omission_mdf,
                                                                           suptitle=None,
                                                                           cluster_order=cluster_order,
                                                                           familiar_only=familiar_only,
                                                                           scalebar_y_shift=scalebar_y_shift,
                                                                           show_response_labels=show_response_labels,
                                                                           response_panel_title=response_panel_title,
                                                                           ax=ax);

    # depth-distribution column: same dim=(n_clusters,1) grid -> aligned row-for-row with the heatmaps
    if add_depth:
        ax_depth = utils.placeAxesOnGrid(fig, dim=(n_clusters, 1), xspan=(0.91, 0.99), yspan=(0, 1),
                                         sharex=True, wspace=0, hspace=0)   # hspace=0 -> rows align with panel C
        ax_depth = np.atleast_1d(np.asarray(ax_depth)).ravel().tolist()
        show_legends = (cre_line == 'Slc17a7-IRES2-Cre')
        if add_area:
            # area column: one axis per cluster row, copying each depth row's y-extent -> exact row alignment
            W = figsize[0]
            ax_area = []
            for i, a_d in enumerate(ax_depth):
                p = a_d.get_position()
                ax_area.append(fig.add_axes([p.x1 + AREA_GAP_IN / W, p.y0, AREA_W_IN / W, p.height],
                                            sharex=ax_area[0] if i else None))
            # stack both legends (depth on top, area below) to the right of the area column
            p0 = ax_area[0].get_position()
            leg_x = p0.x1 + 0.15 * AREA_W_IN / W
            leg_y = p0.y1 + 0.3 * p0.height
            depth_legend = dict(legend_bbox=(leg_x, leg_y), legend_bbox_transform=fig.transFigure)
            area_legend = dict(legend_bbox=(leg_x, leg_y - 1.4 / figsize[1]), legend_bbox_transform=fig.transFigure)
        else:
            depth_legend = {}
        _plot_cluster_depth_column_as_rows(cluster_meta_copy, cre_line, cluster_order, ax_depth,
                                           location='binned_depth',
                                           show_legend=show_legends,
                                           top_title=depth_top_title, **depth_legend)
        if add_area:
            _plot_cluster_depth_column_as_rows(cluster_meta_copy, cre_line, cluster_order, ax_area,
                                               location='targeted_structure',
                                               show_legend=show_legends, legend_title='Area',
                                               top_title=area_top_title, **area_legend)

    if show_suptitle:
        plt.suptitle('Cluster properties for ' + cell_type + ' matched cells',
                     x=0.5, y=0.97, fontsize=16)

    if save_dir:
        if folder is None:
            folder = 'clustering_results'
        utils.save_figure(fig, figsize, save_dir, folder,
                          'cluster_properties_combined_' + cre_line[:3]+suffix)

    return fig


def plot_response_heatmap_for_concatenated_traces(multi_session_df, event_type='images', cell_order=None,
                                                  zscore_traces=False,
                                                  cmap='bone', cbar=False, vmin=0, vmax=0.01, ax=None):
    '''
    for each cell in multi_session_df, take the 'mean_trace' column for each experience level and concatenate them
    Then plot a heatmap with each cell's multi session trace as a row
    Will label x axes at 0 and 0.5 second intervals
    '''

    df = multi_session_df.copy()
    experience_levels = utils.get_experience_levels()

    if event_type == 'images':
        xlim_seconds = [-0.3, 0.8]
    elif event_type == 'changes':
        xlim_seconds = [-1, 0.8]
    elif event_type == 'omissions':
        xlim_seconds = [-1, 1.5]

    if cell_order is not None:
        csids = cell_order
    else:
        csids = df.cell_specimen_id.unique()

    # get one cell's data to construct axes info
    tmp_cell_data = df[df.cell_specimen_id == csids[0]]

    # figure out how to chop timestamps
    timestamps = tmp_cell_data.sort_values(by='experience_level').trace_timestamps.values[0]
    timestamps = np.asarray([np.round(time, 4) for time in timestamps])
    start_ind = np.where(timestamps == xlim_seconds[0])[0][0]
    end_ind = np.where(timestamps == xlim_seconds[1])[0][0]
    chopped_timestamps = timestamps[start_ind:end_ind]
    zero_ind = np.where(chopped_timestamps == 0)[0][0]

    # get xticks for every 0.5 s
    t = 0
    xticks = []
    for t in np.arange(0, xlim_seconds[1], 0.5):
        xticks.append(np.where(chopped_timestamps == t)[0][0])
    xticks = np.asarray(xticks)
    xticks_all_traces = np.hstack((xticks, xticks + len(chopped_timestamps), xticks + len(chopped_timestamps) * 2))

    # get xticklabels
    xticklabels_one_trace = chopped_timestamps[xticks]
    concat_xticklabels = np.hstack((xticklabels_one_trace, xticklabels_one_trace, xticklabels_one_trace))

    # get length of chopped traces for constructing array
    tmp_cell_data['mean_trace'] = [mean_trace[start_ind:end_ind] for mean_trace in tmp_cell_data.mean_trace.values]
    len_one_trace = len(tmp_cell_data.sort_values(by='experience_level').mean_trace.values[0])
    len_concat_traces = len_one_trace * 3

    # make response matrix for cells x concat traces
    response_matrix = np.empty((len(csids), len_concat_traces))

    incomplete_cells = 0
    for i, csid in enumerate(csids):
        cell_data = df[df.cell_specimen_id == csid]
        cell_data = cell_data.sort_values(by='experience_level')
        if len(cell_data) == 3:  # must have all 3 exp levels
            cell_data['mean_trace'] = [mean_trace[start_ind:end_ind] for mean_trace in cell_data.mean_trace.values]
            traces = np.hstack(cell_data.mean_trace.values)
            response_matrix[i, :] = traces
        else:
            incomplete_cells += 1
    # print(incomplete_cells, 'cells without all 3 experience levels')

    if zscore_traces:
        from scipy.stats import zscore
        response_matrix = zscore(response_matrix, axis=1)
        cmap = 'RdGy_r'
        if vmin is None:
            vmin = np.percentile(response_matrix, 5)
        if vmax is None:
            vmax = np.percentile(response_matrix, 95)

    if ax is None:
        fig, ax = plt.subplots()
    if zscore_traces:
        ax = sns.heatmap(response_matrix, cmap=cmap, vmin=vmin, vmax=vmax, cbar=cbar, center=0, ax=ax)
    else:
        ax = sns.heatmap(response_matrix, cmap=cmap, vmin=vmin, vmax=vmax, cbar=cbar, ax=ax)
    ax.set_yticks((0, len(csids)))
    ax.set_yticklabels((0, len(csids)), rotation=0)
    ax.set_ylabel('Cells')
    ax.set_xticks(xticks_all_traces)
    ax.set_xticklabels(concat_xticklabels)
    for i in range(len(experience_levels)):
        ax.vlines(x=len_one_trace * i, ymin=0, ymax=len(csids), linestyle='-', color='w')
        ax.vlines(x=zero_ind + (len_one_trace * i), ymin=0, ymax=len(csids), linestyle='--', color='w')

    return ax


def plot_cell_response_heatmaps_for_clusters(multi_session_df, data_type='events', event_type='images',
                                             xlim_seconds=[-0.3, 0.8], vmax=0.001, ax=None, suptitle=None):
    '''
    Plot heatmaps for all cells in each cluster (as rows) for each experience level (as columns)
    Currently cells are not aligned across rows - TBD
    '''

    import visual_behavior.visualization.ophys.platform_paper_figures as ppf

    tmp = multi_session_df.copy()

    # threshold_percentile = 99.8
    # tmp, outliers = processing.remove_outliers(tmp, threshold_percentile)
    # print(len(outliers), 'total removed')

    # xlim_seconds = [-0.3, 0.8]
    timestamps = tmp.trace_timestamps.values[0]
    timestamps = np.asarray([np.round(time, 4) for time in timestamps])

    row_condition = 'cluster_id'
    col_condition = 'experience_level'

    cluster_ids = np.sort(tmp.cluster_id.unique())
    experience_levels = utils.get_experience_levels()

    # csids = tmp[(tmp.experience_level=='Novel')].sort_values(by=['cell_type', 'mean_response']).cell_specimen_id.values

    if ax is None:
        fig, ax = plt.subplots(len(cluster_ids), 3, figsize=(4, 12), sharex=True, sharey=False)
        if suptitle is not None:
            fig.suptitle(suptitle, x=0.5, y=1.01)
        ax = ax.ravel()
        plt.subplots_adjust(hspace=0, wspace=0)


    ax = ppf.plot_response_heatmaps_for_conditions(tmp, timestamps, data_type, event_type,
                                                   row_condition, col_condition, col_to_sort_by='mean_response', suptitle=None,
                                                   microscope=None, vmax=vmax, xlim_seconds=xlim_seconds,
                                                   xlabel='Time (s)',
                                                   match_cells=False, cbar=False, cbar_label='Avg. calcium events',
                                                   save_dir=None, folder=None, suffix='', ax=ax)

    i = 0
    for r, clust in enumerate(np.sort(cluster_ids)):
        for c, exp in enumerate(experience_levels):
            if r < 33:
                ax[i].set_xticklabels('')
            ax[i].set_yticklabels('')
            if c == 0:
                ax[i].set_ylabel(str(r+1), fontsize=14, rotation=0)
            else:
                ax[i].set_ylabel('')
            i += 1
    return ax

### updated area depth distribution plots & metric comparisons ###


### up to date functions looking at cluster sizes & area/depth distributions for all cre clustering ###

def plot_location_distribution_for_cre_lines(cre_stats, location='layer', order=None,
                                            metric='fraction_cells_location', xlabel='fraction cells', ylabel='',
                                            sharex=True, ax=None, save_dir=None, folder=None):
    '''
    Plots a barplot of the fraction or number of cells (on the x-axis) across locations (on the y-axis),
    with one axis per cre line
    cre_stats is computed using the function get_cluster_proportion_stats_for_locations()

    cre_stats: dataframe, containing one row per cre line / location combination with the following columns:
    location: column in n_cells_table with categorical variable identifying how clusters are split for statistics
    order: order of values in location column to plot on yaxis. If None, will sort location values automatically
    metric: column in n_cells_table with the metric value of interest, such as 'fraction_cells_location' or 'fraction_of_cluster_size', or 'n_cells_location'
    xlabel: string describing metric for x-axis label. If None, will use value of `metric`

    '''
    data = cre_stats.copy().reset_index()

    cre_lines = np.sort(data.cre_line.unique())
    locations = np.sort(data[location].unique())
    if order is None:
        order = locations
    if xlabel is None:
        xlabel = metric

    axes_conditions = cre_lines
    n_axes_conditions = len(axes_conditions)

    if ax is None:
        figsize = (2, 5)
        fig, ax = plt.subplots(n_axes_conditions, 1, figsize=figsize, sharey=True, sharex=sharex)
        ax = ax.ravel()

    i = 0
    for i, cre_line in enumerate(cre_lines):
        cre_data = data[(data.cre_line==cre_line)]
        ax[i] = sns.barplot(data=cre_data, x=metric, y=location, order=order,
                                orient='h', width=0.7, palette='gray', ax=ax[i])
        ax[i].set_title(utils.get_abbreviated_cell_type(cre_line))
        ax[i].set_xlabel('')
        ax[i].set_ylabel(ylabel)
        sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=False, offset=None, trim=False)
    ax[i].set_xlabel(xlabel)

    fig.subplots_adjust(wspace=0.2, hspace=0.8)
    if save_dir:
        fig_title = metric + '_' + location + '_for_cre_lines'
        utils.save_figure(fig, figsize, save_dir, folder, fig_title)
    return ax


def plot_location_distribution_across_clusters_for_cre_lines(n_cells_table, location='layer', order=None,
                                                             metric='fraction_cells_location', xlabel='fraction cells',
                                                             significance_col='bh_significant', sharex=True,
                                                             ax=None, save_dir=None, folder=None):
    '''
    Plots a barplot of the fraction or number of cells (on the x-axis) across locations (on the y-axis),
    with cre lines as rows and cluster IDs as columns. Stats are plotted as red stars above plots.
    n_cells_table is computed using the function get_cluster_proportion_stats_for_locations()

    n_cells_table: dataframe, containing one row per cre line / cluster / location combination with the following columns:
    location: column in n_cells_table with categorical variable identifying how clusters are split for statistics
    order: order of values in location column to plot on yaxis. If None, will sort location values automatically
    metric: column in n_cells_table with the metric value of interest, such as 'fraction_cells_location' or 'fraction_of_cluster_size', or 'n_cells_location'
    xlabel: string describing metric for x-axis label. If None, will use value of `metric`
    significance_col: Boolean column in n_cells_table indicating whether the comparison was significant (ex: 'bh_significant' or 'significant')

    '''
    data = n_cells_table.copy().reset_index()

    cre_lines = np.sort(data.cre_line.unique())
    cluster_ids = np.sort(data.cluster_id.unique())
    locations = np.sort(data[location].unique())
    if order is None:
        order = locations
    if xlabel is None:
        xlabel = metric

    axes_conditions = cluster_ids
    n_axes_conditions = len(axes_conditions)
    if len(locations) == 2:
        fig_height = 2.2
    else:
        fig_height = 3*1+(0.2*len(locations))

    # fig_height = 2
    if sharex == False:
        fig_height = fig_height+1

    if ax is None:
        figsize = (2 * n_axes_conditions, fig_height)
        fig, ax = plt.subplots(3, n_axes_conditions, figsize=figsize, sharey=False, sharex=False)
        ax = ax.ravel()

    i = 0
    for c, cre_line in enumerate(cre_lines):
        for x, cluster_id in enumerate(cluster_ids):
            cluster_data = data[(data.cre_line==cre_line)& (data.cluster_id==cluster_id)]
            ax[i] = sns.barplot(data=cluster_data, x=metric, y=location, hue=location, order=order,
                                    orient='h', width=0.7, palette='gray', ax=ax[i], legend=False)
            # ax[i].get_legend().remove()
            if sharex == True:
                ax[i].set_xlim([0, data[metric].max()])
            if c == 0:
                ax[i].set_title('Cluster '+str(cluster_id))
            if c == 2:
                ax[i].set_xlabel(xlabel)
            if x == 0:
                ax[i].set_ylabel(utils.get_abbreviated_cell_type(cre_line), fontsize=20)
            else:
                ax[i].set_ylabel('')
                ax[i].set_yticks([])
            if c < 2:
                ax[i].set_xlabel('')
                if sharex == True:
                    ax[i].set_xticks([])
                sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=True, offset=None, trim=False)
            else:
                sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=False, offset=None, trim=False)
            # if there are no cells here, dont plot xticks
            # if len(cluster_data[metric].values) == 0:
            #         ax[i].set_xticks([])
            # plot asterix for significant comparisons
            if cluster_data[significance_col].any():
                x_pos = cluster_data[metric].max()+0.02 # xlocation slightly further to the right than max value
                # x_pos = data[metric].max()-0.01 # put star at max x value
                ax[i].text(x_pos, len(locations)/2., '*', fontsize=24, color=sns.color_palette()[3],
                        horizontalalignment='center', verticalalignment='center')

            i+=1

    suptitle = ''
    if suptitle is not None:
        plt.suptitle(suptitle, x=0.52, y=1.04, fontsize=18)
    if sharex == True:
        hspace = 0.3
    else:
        hspace = 0.5
    fig.subplots_adjust(wspace=0.2, hspace=hspace)
    if save_dir:
        fig_title = metric + '_' + location + '_split_by_cre'
        utils.save_figure(fig, figsize, save_dir, folder, fig_title)
    return ax


def plot_cluster_metric_comparison_scatterplot(cluster_metrics, cluster_meta, y='layer_index', x='exp_mod_direction',
                                               hue='cell_type', save_dir=None, folder=None):
    '''
        Plot a scatterplot showing comparison of two metric values for each cre line / cluster combination
        x & y must be columns in cluster_metrics table
        cluster_metrics should have one row for each cre line / cluster ID, with cre/clusterID is indices,
        with columns for various metrics computed at the cluster level
        hue is typically 'cre_line' but could be another categorical variable / metadata value in cluster_metrics
        size will be set to 'fraction_cells_cluster', which should be a column in cluster_metrics
    '''

    if 'layer_index' not in cluster_metrics.columns:
        # get experience modulation & other metrics computed on average coding scores for each cluster
        # compute area/depth distributions
        location = 'layer'
        n_cells_table = processing.get_cluster_proportion_stats_for_locations(cluster_meta, location=location)
        # add layer index metric (upper-lower/sum)
        cluster_metrics = processing.add_layer_index_to_cluster_metrics(cluster_metrics, n_cells_table)

    cluster_metrics = cluster_metrics.reset_index()  # reset so cre & cluster ID can be used in plot
    hue_order = np.sort(cluster_metrics[hue].unique())
    cell_type_colors = utils.get_cell_type_colors()
    cluster_metrics['Cluster size'] = cluster_metrics['fraction_cells_cluster']
    size = 'Cluster size'
    if hue in ['cre_line', 'cell_type']:
        cluster_metrics['Cell class'] = cluster_metrics['cell_type']
        hue = 'Cell class'

    figsize = (3.5, 3.5)
    fig, ax = plt.subplots(figsize=figsize)
    ax = sns.scatterplot(data=cluster_metrics, x=x, y=y, hue=hue, hue_order=hue_order, palette=cell_type_colors,
                         size=size, sizes=(1, 250), alpha=0.8, linewidth=2, ax=ax)
    ax.set_ylim(-1, 1)
    ax.set_xlim(-1, 1)
    ax.legend(bbox_to_anchor=(1, 1), fontsize='x-small')  # labels=[utils.get_abbreviated_cell_type(cre_line) for cre_line in cre_lines])
    if y == 'layer_index':
        ax.set_ylabel('<- Lower --- Upper ->')
    if x in ['exp_mod_direction', 'experience_modulation']:
        ax.set_xlabel('<- Familiar --- Novel ->')
    ax.axvline(x=0, ymin=0, ymax=1, linestyle='--', color='gray')
    ax.axhline(y=0, xmin=0, xmax=1, linestyle='--', color='gray')

    # reset index to plot cluster ID for each data point
    cluster_metrics = cluster_metrics.set_index([hue, 'cluster_id'])
    for index in cluster_metrics.index.values:
        cluster_id = index[1]
        x_pos = cluster_metrics.loc[index, x]
        y_pos = cluster_metrics.loc[index, y]
        ax.text(x=x_pos, y=y_pos, s=str(cluster_id), fontsize=12, color='gray', ha='left', va='bottom')

    if save_dir:
        filename = x + '_' + y + '_scatterplot_for_' + hue
        utils.save_figure(fig, figsize, save_dir, folder, filename)


### older area depth distribution plots ###

def plot_fraction_cells_by_area_depth(cluster_meta, n_clusters_cre, normalize=True, label='fraction of cells', save_dir=None, folder=None):
    """
    plots either the number (normalize=False) or fraction (normalize=True) of cells per area and depth for each cluster
    fraction of cells is computed by taking the total number of cells for each area and depth
    and computing what fraction of that total belongs in each cluster
    does not explicitly account for sampling bias
    """
    cre_lines = get_cre_lines(cluster_meta)
    n_clusters = [n_clusters_cre[cre] for cre in cre_lines]

    figsize = (24, 2)
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw={'width_ratios': n_clusters})

    for i, cre_line in enumerate(cre_lines):
        cre_meta = cluster_meta[cluster_meta.cre_line == cre_line]
        frequency = processing.make_frequency_table(cre_meta, groupby_columns=['targeted_structure', 'layer'], normalize=normalize)
        frequency = frequency.T  # transpose so that rows are locations and cols are cluster IDs
        ax[i] = sns.heatmap(frequency, vmin=0, cmap='Purples', ax=ax[i], cbar_kws={'shrink': 0.8, 'label': label})
        ax[i].set_ylim((0, len(frequency.index)))
        ax[i].set_xlim(-0.5, len(frequency.columns) + 0.5)
        ax[i].set_ylabel('')
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))
    plt.subplots_adjust(wspace=0.5)
    if save_dir:
        if normalize:
            filename = 'fraction_cells_per_area_depth'
        else:
            filename = 'number_cells_per_area_depth'
        utils.save_figure(fig, figsize, save_dir, folder, filename)


def plot_cell_stats_per_cluster_for_areas_depths(cluster_meta, cell_count_stats, n_clusters_cre, value_to_plot,
                                                 cbar_label='counts', cmap='Purples', vmin=0, vmax=1,
                                                 cluster_order=None, save_dir=None, folder=None, suffix=None):
    """
    plot heatmap with area/depth combinations as rows and cluster IDs as columns, with values defined by values_to_plot

    cell_count_stats: dataframe with one row for each cre_line, cluster, area, and depth and columns for
                        different cell count values (ex: 'relative_to_random' which is the fraction of cells per loc per cluster relative to chance)
    value_to_plot: column in cell_count_stats to use for heatmap values
    cluster_order: dictionary with keys for cre lines where values are order of cluster IDs to arrange xaxis by
    """
    cre_lines = get_cre_lines(cluster_meta)
    n_clusters = [n_clusters_cre[cre] for cre in cre_lines]
    # get area and depth combos in correct order
    locations = np.sort(cell_count_stats.location.unique())

    figsize = (24, 2.25)
    fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw={'width_ratios': n_clusters}, sharey=False)

    for i, cre_line in enumerate(cre_lines):

        # pivot stats to get number of cells per area and depth by cluster ID
        data = cell_count_stats[(cell_count_stats.cre_line == cre_line)]
        data = data.pivot(index='cluster_id', columns='location', values=value_to_plot)
        # sort area / depth combos
        data = data[locations]
        # sort clusters
        if cluster_order is not None:
            data = data.loc[cluster_order[cre_line]]
        ax[i] = sns.heatmap(data.T, vmin=vmin, vmax=vmax, cmap=cmap, ax=ax[i],
                            cbar_kws={'shrink': 0.8, 'label': cbar_label})
        ax[i].set_ylim((0, len(data.columns)))
        ax[i].set_xticklabels(data.index, )  # rotation=0, horizontalalignment='center')
        ax[i].set_xlim(0, len(data.index))
        ax[i].set_ylabel('')
        ax[i].set_xlabel('Cluster ID')
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))
    # ax[i].set_xlim(ax[i].get_xlim()[::-1])
    plt.subplots_adjust(wspace=0.4)
    if save_dir:
        filename = value_to_plot + '_per_area_depth_' + suffix
        utils.save_figure(fig, figsize, save_dir, folder, filename)


def plot_dropout_heatmaps_for_clusters_sorted(cluster_meta, feature_matrix, cluster_order=None,
                                              save_dir=None, folder=None, sort_type=''):
    """
    Plot average dropout score heatmap for each cluster in each cre_line
    Plot format is 6 rows x 1-3 columns depending on how many clusters there are

    cluster_order: dictionary with keys for cre_lines, values as desired order of clusters for each cre line
    sort_type: string indicating how clusters are sorted to use in saved filename
    """

    for cre_line in get_cre_lines(cluster_meta):

        if cluster_order is None:  # if cluster_order not provided, sort by original cluster_id
            clusters = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
            sort_type = 'cluster_id'
        else:  # otherwise sort by provided cluster_order for this cre_line
            clusters = cluster_order[cre_line]
        n_clusters = len(clusters)

        if n_clusters <= 6:
            figsize = (1.75, 14)
            fig, ax = plt.subplots(6, 1, figsize=figsize, sharex=True, sharey=True)
        elif n_clusters <= 12:
            figsize = (4, 14)
            fig, ax = plt.subplots(6, 2, figsize=figsize, sharex=True, sharey=True)
        elif n_clusters <= 18:
            figsize = (5.5, 14)
            fig, ax = plt.subplots(6, 3, figsize=figsize, sharex=True, sharey=True)
        else:
            print('too many clusters to plot, adapt plotting code if needed')
        ax = ax.ravel()

        # loop through clusters in sorted order
        for i, cluster_id in enumerate(clusters):
            # generate and label plot for original cluster_id
            #             original_cluster_id = cluster_meta[(cluster_meta.cre_line==cre_line)&(cluster_meta[sort_col]==cluster_id)].original_cluster_id.unique()[0]
            ax[i] = plot_dropout_heatmap(cluster_meta, feature_matrix, cluster_id, cre_line, ax=ax[i])

        plt.suptitle(get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.51, y=.95, fontsize=16)
        plt.subplots_adjust(hspace=0.6, wspace=0.4)
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder,
                              'cluster_heatmaps_' + sort_type + '_sort_' + cre_line.split('-')[0])



### older methods of plotting area / depth distributions across clusters ###

def plot_pct_rel_to_chance_for_cluster(cre_counts, cluster_id, ax=None):
    """
    Plots the % of cells in each area and depth relative to chance for a given cluster
    including whether the actual cell count is significantly greater than chance
    y values are depths, hue is for areas

    cre_counts: counts of cells and chance levels per cluster limited to a given cre line
                must include columns: targeted_structure, layer, relative to random, sig_greater
    cluster_id: cluster id to plot
    """
    order = list(np.sort(cre_counts.layer.unique())[::-1])
    hue_order = list(np.sort(cre_counts.targeted_structure.unique())[::-1])

    if ax is None:
        fig, ax = plt.subplots()

    data = cre_counts[cre_counts.cluster_id == cluster_id]
    ax = sns.barplot(data=data, y='layer', x='relative_to_random', order=order, orient='h',
                     hue='targeted_structure', hue_order=hue_order, palette='Greys', ax=ax)
    ax.set_ylim(-0.5, 1.5)

    sig_data = data[data.sig_greater == True]
    for row in range(len(sig_data)):
        row_data = sig_data.iloc[row]
        layer_ind = order.index(row_data.layer)
        area_ind = hue_order.index(row_data.targeted_structure)
        if area_ind == 0:
            y_pos = layer_ind - 0.25
        elif area_ind == 1:
            y_pos = layer_ind + 0.25
        x_pos = row_data.relative_to_random * 1.2
        ax.plot(x_pos, y_pos, marker='*', color='k')

    ax.legend(fontsize='small', title_fontsize='small')
    ax.set_xlabel('% rel. to chance', fontsize=14)
    ax.set_yticklabels(order, fontsize=12)
    ax.set_ylabel('')
    # flip axes so upper layer is on top
    ax.set_ylim(ax.get_ylim()[::-1])
    sns.despine(ax=ax, left=True, bottom=True)
    # make fonts small
    ax = standardize_axes_fontsize(ax)
    return ax


def plot_proportion_cells_for_cluster(cre_proportion, cluster_id, ci_df=None, ax=None, orient='v', small_fontsize=True):
    """
    Plots the proportion of cells in each area and depth for a given cluster
    x values are areas & depths, y values are proportion cells

    proportion: proportion of cells relative to cluster average per cluster limited to a given cre line
                must include columns: location, proportion_cells, cluster_id, sig_greater
    cluster_id: cluster id to plot
    ci_df: dataframe of confidence intervals per location per cluster
    """

    if 'location' not in cre_proportion.keys():
        print('location column must be in cre_proportion df provided to plot_proportion_cells_per_cluster function')

    locations = list(np.sort(cre_proportion.location.unique()))  # make sure to sort so it matches the data and ci order
    colormap = sns.color_palette("Paired", len(locations))

    if ci_df is None:
        ci = np.zeros(len(locations))
    else:
        # make sure to sort by location so it matches the data
        ci = ci_df[ci_df['cluster_id'] == cluster_id].sort_values('location')['CI'].values

    if ax is None:
        fig, ax = plt.subplots()

    data = cre_proportion[cre_proportion.cluster_id == cluster_id]
    data = data.sort_values('location')  # make sure to sort by location so it matches the ci
    if orient == 'v':
        ax = sns.barplot(data=data, x='location', y='proportion_cells', order=locations, yerr=ci, orient='v', palette=colormap, ax=ax)
        ax.set_ylabel('proportion cells\n rel. cluster avg.', fontsize=14)
        ax.set_xticklabels(locations, rotation=90)
        ax.set_xlabel('')
        # flip axes so V1 and/or upper layer is first
        ax.set_xlim(ax.get_xlim()[::-1])
        ax.tick_params(axis='x', length=0)
    elif orient == 'h':
        ax = sns.barplot(data=data, y='location', x='proportion_cells', order=locations, yerr=ci, orient='h', palette=colormap, ax=ax)
        ax.set_xlabel('proportion cells\n rel. cluster avg.', fontsize=14)
        ax.set_yticklabels(locations, rotation=0)
        ax.set_ylabel('')
        # flip axes so V1 and/or upper layer is first
        ax.set_ylim(ax.get_ylim()[::-1])
        ax.tick_params(axis='y', length=0)

    # ax.set_xticks([])
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

    # sns.despine(ax=ax, left=True, bottom=True)
    # make fonts small
    if small_fontsize:
        ax = standardize_axes_fontsize(ax)
    return ax


def plot_fraction_cells_per_area_depth(cre_fraction, cluster_id, ax=None):
    """
    Plots the fraction of cells in each area and depth relative to
    the total number of cells in that area & depth for a given cre line

    cre_counts: counts of cells and chance levels per cluster limited to a given cre line
                must include columns: targeted_structure, layer, relative to random, sig_greater
    cluster_id: cluster id to plot
    """
    order = np.sort(cre_fraction.layer.unique())[::-1]
    hue_order = np.sort(cre_fraction.targeted_structure.unique())[::-1]

    if ax is None:
        fig, ax = plt.subplots()

    data = cre_fraction[cre_fraction.cluster_id == cluster_id]
    ax = sns.barplot(data=data, y='layer', x='fraction_cells_per_area_depth', order=order, orient='h',
                     hue='targeted_structure', hue_order=hue_order, palette='Greys', ax=ax)
    ax.set_ylim(-0.5, 1.5)

    ax.legend(fontsize='small', title_fontsize='small')
    ax.set_xlabel('Fraction cells', fontsize=14)
    ax.set_yticklabels(order, fontsize=12)
    ax.set_ylabel('')
    # flip axes so upper layer is on top
    ax.set_ylim(ax.get_ylim()[::-1])
    sns.despine(ax=ax, left=True, bottom=True)

    # set font sizes for ticks and labels
    ax = standardize_axes_fontsize(ax)
    return ax


### various ways of plotting different types of information about clusters ###

def plot_population_average_response_for_cluster(cluster_mdf, cre_line, cluster_id, change=False, omitted=True,
                                                 small_fontsize=True, alpha=0.1, ax=None):
    """
    Plots the population average response across experience levels for a give cluster from a given cre line

    cluster_mdf: multi_session_mean_df loaded using get_multi_session_df_for_conditions, with cluster_ids added as a column
    cre_line: string for cre-line to use
    cluster_id: id for cluster to plot
    """
    hue_column = 'experience_level'
    hue_conditions = np.sort(cluster_mdf[hue_column].unique())
    timestamps = cluster_mdf['trace_timestamps'][0]
    if change:
        xlim_seconds = [-1, 0.75]
    elif omitted:
        xlim_seconds = [-1, 1.5]
    else:
        xlim_seconds = [0.5, 0.75]
    colors = utils.get_experience_level_colors()

    if ax is None:
        fig, ax = plt.subplots()
    for c, hue in enumerate(hue_conditions):
        traces = cluster_mdf[(cluster_mdf.cre_line == cre_line) & (cluster_mdf.cluster_id == cluster_id) & (
            cluster_mdf[hue_column] == hue)].mean_trace.values
        ax = utils.plot_mean_trace(np.asarray(traces), timestamps, ylabel='response',
                                   legend_label=hue, color=colors[c], interval_sec=1,
                                   plot_sem=False, xlim_seconds=xlim_seconds, ax=ax)
    ax = utils.plot_flashes_on_trace(ax, timestamps, change=change, omitted=omitted, alpha=alpha)
    ax.set_xlabel('Time (s)')
    if small_fontsize:
        ax = standardize_axes_fontsize(ax)
    return ax


def plot_clusters_row(cluster_meta, feature_matrix, cre_line,
                      sort_order=None, rename_clusters=False, save_dir=None, folder=None, suffix='', abbreviate_experience=True, formats=['.png', '.pdf']):
    """
    For each cluster in a given cre_line, plots dropout heatmaps, fraction cells per area/depth relative to chance,
    fraction cells per cluster per area/depth, and population average omission response.
    Will sort clusters according to sort_order dict if provided

    :param cluster_meta: table of metadata for each cell_specimen_id (rows), including cluster_id for each cell_specimen_id
    :param feature_matrix: dropout scores for matched cells with experience levels x features as cols, cells as rows
    :param cre_line: cre line to plot for
    :param sort_order: dictionary with cre_lines as keys, sorted cluster_ids as values
    :param rename_clusters: bool, if clusters ids are not sorted by their size, use sort order to rename cluster ids
    :param save_dir: directory to save plot to
    :param folder: folder within save_dir to save plot to
    :param suffix: string to be appended to end of filename
    :return:
    """

    cluster_ids = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
    # if order to sort clusters is provided, use it
    if sort_order:
        if rename_clusters is False:
            cluster_ids = sort_order[cre_line]
        else:
            cluster_remap = {}
            for new_id, old_id in enumerate(sort_order[cre_line]):
                cluster_remap[old_id] = new_id + 1
            cluster_meta['cluster_id'].replace(cluster_remap, inplace=True)

    n_clusters = len(cluster_ids)

    n_rows = 1
    figsize = (n_clusters * 3.5, n_rows * 2)
    fig, ax = plt.subplots(n_rows, n_clusters, figsize=figsize, sharex='row', sharey='row')
    # gridspec_kw={'height_ratios': [1, 0.75]})
    ax = ax.ravel()
    for i, cluster_id in enumerate(cluster_ids):
        # plot mean dropout heatmap for this cluster
        ax[i] = plot_dropout_heatmap(cluster_meta, feature_matrix, cluster_id, cre_line,
                                     abbreviate_experience=abbreviate_experience, abbreviate_features=True, ax=ax[i])

        # # population average for this cluster
        # ax[i + (n_clusters * 1)] = plot_population_average_response_for_cluster(cluster_mdf, cre_line, cluster_id,
        #                                                                         ax=ax[i + (n_clusters * 1)])
        # ax[i + (n_clusters * 1)].set_xlabel('time (s)')
        # if i > 0:
        #     ax[i + (n_clusters * 1)].set_ylabel('')

    fig.subplots_adjust(hspace=1.2, wspace=0.6)
    # fig.suptitle(get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.52, y=1.1, fontsize=16)
    # fig.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'clusters_row_' + cre_line.split('-')[0] + suffix, formats=formats)


def plot_clusters_column(cluster_meta, feature_matrix, cre_line,
                         sort_order=None, save_dir=None, folder=None, suffix='', formats=['.png', '.pdf']):
    """
    For each cluster in a given cre_line, plots dropout heatmaps, fraction cells per area/depth relative to chance,
    fraction cells per cluster per area/depth, and population average omission response.
    Will sort clusters according to sort_order dict if provided

    :param cluster_meta: table of metadata for each cell_specimen_id (rows), including cluster_id for each cell_specimen_id
    :param feature_matrix: dropout scores for matched cells with experience levels x features as cols, cells as rows
    :param cre_line: cre line to plot for
    :param sort_order: dictionary with cre_lines as keys, sorted cluster_ids as values
    :param save_dir: directory to save plot to
    :param folder: folder within save_dir to save plot to
    :param suffix: string to be appended to end of filename
    :return:
    """

    cluster_ids = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
    # if order to sort clusters is provided, use it
    if sort_order:
        cluster_ids = sort_order[cre_line]
    n_clusters = len(cluster_ids)

    n_rows = 1
    figsize = ( n_rows * 2, n_clusters * 3.5)
    fig, ax = plt.subplots(n_clusters, n_rows, figsize=figsize, sharex='row', sharey='row')
    # gridspec_kw={'height_ratios': [1, 0.75]})
    ax = ax.ravel()
    for i, cluster_id in enumerate(cluster_ids):
        # plot mean dropout heatmap for this cluster
        ax[i] = plot_dropout_heatmap(cluster_meta, feature_matrix, cluster_id, cre_line,
                                     abbreviate_experience=True, abbreviate_features=True, ax=ax[i])

        # # population average for this cluster
        # ax[i + (n_clusters * 1)] = plot_population_average_response_for_cluster(cluster_mdf, cre_line, cluster_id,
        #                                                                         ax=ax[i + (n_clusters * 1)])
        # ax[i + (n_clusters * 1)].set_xlabel('Time (s)')
        # if i > 0:
        #     ax[i + (n_clusters * 1)].set_ylabel('')

    fig.subplots_adjust(hspace=1.2, wspace=0.6)
    # fig.suptitle(get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.52, y=1.1, fontsize=16)
    # fig.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'clusters_column_' + cre_line.split('-')[0] + suffix, formats=formats)


def plot_clusters_stats_pop_avg_rows(cluster_meta, feature_matrix, multi_session_df, cre_line,
                                     columns_to_groupby=['targeted_structure', 'layer'], change=False, omitted=True,
                                     sort_order=None, save_dir=None, folder=None, suffix='', alpha=0.05):
    """
    For each cluster in a given cre_line, plots dropout heatmaps, fraction cells per location (area and/or depth) relative to the cluster average,
    fraction cells per cluster per area/depth, and population average omission response.
    Will sort clusters according to sort_order dict if provided
    Proportion cells per location is computed by glm_clustering code

    :param cluster_meta: table of metadata for each cell_specimen_id (rows), including cluster_id for each cell
    :param feature_matrix: dropout scores for matched cells with experience levels x features as cols, cells as rows
    :param multi_session_df: table of cell responses for a set of conditions, from loading.get_multi_session_df_for_conditions()
    :param cre_line: cre line to plot for
    :param columns_to_groupby: columns in cluster_meta to use when computing proportion cells per location;
                                location is defined as the concatenation of the groups in columns_to_groupby
    :param sort_order: dictionary with cre_lines as keys, sorted cluster_ids as values
    :param save_dir: directory to save plot to
    :param folder: folder within save_dir to save plot to
    :param suffix: string to be appended to end of filename
    :param alpha: int for confidence intervals, default = 0.05, set to None if would like to exclude errorbars
    :return:
    """
    # add cluster_id to multi_session_df
    cluster_mdf = multi_session_df.merge(cluster_meta[['cluster_id']], on='cell_specimen_id', how='inner')
    cluster_ids = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
    # if order to sort clusters is provided, use it
    if sort_order:
        cluster_ids = sort_order[cre_line]
    n_clusters = len(cluster_ids)

    # if using a numeric value column, like 'binned_depth', convert to a string so downstream code doesnt break
    if 'binned_depth' in columns_to_groupby:
        cluster_meta['binned_depth'] = [str(depth) for depth in cluster_meta.binned_depth.values]

    # location column is a categorical variable (string) that can be a combination of area and depth or just area or depth (or whatever)
    cluster_meta = processing.add_location_column(cluster_meta, columns_to_groupby)

    # limit to this cre line
    cluster_meta_cre = cluster_meta[cluster_meta.cre_line == cre_line].copy()

    # compute CI for this cre line, cluster id and location
    if alpha is not None:
        ci_df = processing.get_CI_for_clusters(cluster_meta, columns_to_groupby, alpha=alpha, type_of_CI='mpc', cre='all')
        ci_df = ci_df[ci_df.cre_line == cre_line]
    else:
        ci_df = None
    # compute proportion cells per location for each cluster and stats using glm_clustering code
    # computes proportions for all cre lines so need to limit to this cre afterwards
    proportions, stats_table = processing.get_proportion_cells_rel_cluster_average(cluster_meta, cluster_meta.cre_line.unique(),
                                                                                   columns_to_groupby)
    cre_proportions = proportions[proportions.cre_line == cre_line]
    cre_stats = stats_table[stats_table.cre_line == cre_line]

    # max confidence interval to know where to plot the significance bar
    y_max = cre_proportions['proportion_cells'].max()
    dh = y_max * 0.2  # extra y space for plotting significance star
    ci_error = ci_df['CI'].max()  # use this max to plot vertical line for stats at the same height for all clusters
    bary = np.array([y_max, y_max]) + ci_error  # height of the vertical line for statistics comparison

    # plot
    n_rows = 3  # 4 if including proportion plots
    figsize = (n_clusters * 2.5, n_rows * 2.5)
    fig, ax = plt.subplots(n_rows, n_clusters, figsize=figsize, sharex='row', sharey='row',
                           gridspec_kw={'height_ratios': [1, 0.75, 1.5]})
    ax = ax.ravel()
    for i, cluster_id in enumerate(cluster_ids):
        # plot mean dropout heatmap for this cluster
        ax[i] = plot_dropout_heatmap(cluster_meta_cre, feature_matrix, cluster_id, cre_line, small_fontsize=True, ax=ax[i])

        # plot population averages per cluster
        ax[i + (n_clusters * 1)] = plot_population_average_response_for_cluster(cluster_mdf, cre_line, cluster_id, change, omitted,
                                                                                ax=ax[i + (n_clusters * 1)])
        ax[i + (n_clusters * 1)].set_xlabel('Time (s)')
        if i > 0:
            ax[i + (n_clusters * 1)].set_ylabel('')

        # plot proportion of cells per cluster relative to cluster average, with stats
        # get confidence intervals for this cluster id
        ax[i + (n_clusters * 2)] = plot_proportion_cells_for_cluster(cre_proportions, cluster_id, ci_df=ci_df, ax=ax[i + (n_clusters * 2)])
        # abbreviate area names
        xticklabels = [ax[i + (n_clusters * 2)].get_xticklabels()[y].get_text() for y in range(len(ax[i + (n_clusters * 2)].get_xticklabels()))]
        abbreviated_xticklabels = [get_abbreviated_location(xticklabel, abbrev_layer=False) for xticklabel in xticklabels]
        ax[i + (n_clusters * 2)].set_xticklabels(abbreviated_xticklabels, rotation=90)

        # plot significance with bh corrected chi-square test
        this_s = cre_stats.loc[cluster_id]
        if this_s['bh_significant'] == True:
            barx = [int(len(cre_proportions.location.unique())) - 1, 0]
            mid = np.mean(barx) + 0.25
            ax[i + (n_clusters * 2)].plot(barx, bary, color='k')
            if this_s['imq'] < 0.0005:
                text = '***'
            elif this_s['imq'] < 0.005:
                text = '**'
            elif this_s['imq'] < 0.05:
                text = '*'
            ax[i + (n_clusters * 2)].text(mid, bary[0] + dh, text, color='k', fontsize=20)

        if i > 0:
            ax[i + (n_clusters * 2)].set_ylabel('')

    # legend for leftmost plot for pct chance
    # ax[(0 + n_clusters *2)].legend(loc='lower right', fontsize='x-small')

    fig.subplots_adjust(hspace=1.2, wspace=0.6)
    fig.suptitle(get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.51, y=1.01, fontsize=16)
    # fig.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'clusters_stats_rows_' + cre_line.split('-')[0] + suffix)


def plot_cluster_data(cluster_meta, feature_matrix, cre_line, cluster_id, multi_session_df=None,
                      columns_to_groupby=['targeted_structure', 'layer'], change=False, omitted=True,
                      abbreviate_features=True, abbreviate_experience=True,
                      save_dir=None, ax=None):
    """
    for a given cluster_id,
    plots the cluster average dropout scores as heatmap of matrix of features x experience levels,
    population average for cluster if multi_session_df is provided, otherwise will plot
    overall size of cluster within the cre line as a pie chart,
    and the proportion of cells relative to cluster average as barplot with stats
    """
    # get relevant data
    cre_csids = cluster_meta[(cluster_meta['cre_line'] == cre_line)].index.values
    this_cluster_meta = cluster_meta[(cluster_meta['cluster_id'] == cluster_id) &
                                     (cluster_meta['cre_line'] == cre_line)]
    this_cluster_csids = this_cluster_meta.index.values
#     feature_matrix_cre = processing.get_feature_matrix_for_cre_line(feature_matrix, cluster_meta, cre_line)
#     mean_dropout_df = feature_matrix_cre.loc[this_cluster_csids].mean().unstack()

    # plot
    if ax is None:
        figsize = (12, 2.5)
        fig, ax = plt.subplots(1, 3, figsize=figsize, gridspec_kw={'width_ratios': [1, 1, 1]})
        fig.subplots_adjust(wspace=0.7)

    # cluster average dropout scores heatmap
    if multi_session_df is not None:  # if using pop avg instead of pie chart of cluster size, put cluster size in title
        cluster_size_in_title = True
    else:
        cluster_size_in_title = False
    ax[0] = plot_dropout_heatmap(cluster_meta, feature_matrix, cluster_id, cre_line,
                                 abbreviate_features=abbreviate_features, abbreviate_experience=abbreviate_experience,
                                 small_fontsize=False, cluster_size_in_title=cluster_size_in_title, ax=ax[0])

    # plot population average or pie chart of cluster size
    i = 2  # plot in third column
    if multi_session_df is not None:
        cluster_mdf = multi_session_df.merge(cluster_meta.reset_index()[['cell_specimen_id', 'cluster_id']],
                                             on='cell_specimen_id', how='inner')
        ax[i] = plot_population_average_response_for_cluster(cluster_mdf, cre_line, cluster_id, change, omitted,
                                                             small_fontsize=False, ax=ax[i])
    else:
        # pie chart of overall cluster size
        # size is ratio of number of cells in this cluster vs all cells in this cre line
        fraction_cre = len(this_cluster_csids) / float(len(cre_csids))
        fraction = np.round(fraction_cre * 100, 1)
        colors = utils.get_cre_line_color_dict()
        ax[i].pie(x=[fraction, 100 - fraction], colors=[colors[cre_line], [0.8, 0.8, 0.8]],
                  startangle=0, radius=1.8, center=(-1, 0))
        ax[i].set_title(str(fraction) + '%', loc='left')
        ax[i].set_xlim(-2, 2)
        ax[i].set_ylim(-2, 2)

    # fraction cells per area depth
    # get proportion cells relative to cluster average
    proportions, stats_table = processing.get_proportion_cells_rel_cluster_average(cluster_meta, cluster_meta.cre_line.unique(), columns_to_groupby)
    # limit to this cre line
    cre_proportions = proportions[proportions.cre_line == cre_line]
    cre_stats = stats_table[stats_table.cre_line == cre_line]
    # get max proportion value regardless of sign
    xlim = cre_proportions.proportion_cells.abs().max()
    barx = [xlim, xlim]  # x location to put stats bar

    # plot proportions
    i = 1  # plot in second column
    ax[i] = plot_proportion_cells_for_cluster(cre_proportions, cluster_id, ci_df=None, ax=ax[i], orient='h', small_fontsize=False)
    yticklabels = [ax[i].get_yticklabels()[y].get_text() for y in range(len(ax[i].get_yticklabels()))]
    abbreviated_yticklabels = [get_abbreviated_location(yticklabel, abbrev_layer=False) for yticklabel in yticklabels]
    ax[i].set_yticklabels(abbreviated_yticklabels)
    ax[i].set_xlabel('proportion')

    # plot significance with bh corrected chi-square test
    this_s = cre_stats.loc[cluster_id]
    if this_s['bh_significant'] == True:
        bary = [int(len(cre_proportions.location.unique())) - 1, 0]  # bar y is length of # locations
        mid = np.mean(bary)  # midpoint is mean of # locations
        ax[i].plot([x * 1.1 for x in barx], bary, color=[0.7, 0.7, 0.7])
        if this_s['imq'] < 0.0005:
            sig_text = '***'
        elif this_s['imq'] < 0.005:
            sig_text = '**'
        elif this_s['imq'] < 0.05:
            sig_text = '*'
        else:
            sig_text = ''
        ax[i].text(barx[0] * 1.2, mid, sig_text, color='k', rotation=90)
    ax[i].set_xlim(-xlim * 1.2, xlim * 1.2)

    if save_dir:
        if multi_session_df is not None:
            suffix = '_pop_avg'
        else:
            suffix = ''
        if len(columns_to_groupby) == 1:
            folder = 'individual_cluster_plots_' + columns_to_groupby[0] + suffix
        elif len(columns_to_groupby) == 2:
            folder = 'individual_cluster_plots_' + columns_to_groupby[0] + '_' + columns_to_groupby[1] + suffix
        else:
            print('function cant handle columns_to_groupby of greater than length 2')
        utils.save_figure(fig, figsize, save_dir, folder, cre_line[:3] + '_cluster_' + str(cluster_id))
    return ax


def plot_clusters_stats_pop_avg_cols(cluster_meta, feature_matrix, multi_session_df, cre_line,
                                     columns_to_groupby=['targeted_structure', 'layer'],
                                     sort_order=None, save_dir=None, folder=None, suffix=''):
    """
    For each cluster in a given cre_line, plots dropout heatmaps,
    proportion cells per area/depth relative to cluster average,
    and population average omission response.
    Will sort clusters according to sort_order dict if provided

    :param cluster_meta: table of metadata for each cell_specimen_id (rows), including cluster_id for each cell
    :param feature_matrix: dropout scores for matched cells with experience levels x features as cols, cells as rows
    :param multi_session_df: table of cell responses for a set of conditions, from loading.get_multi_session_df_for_conditions()
    :param cre_line: cre line to plot for
    :param columns_to_groupby: columns in cluster_meta to use when computing proportion cells per location;
                                location is defined as the concatenation of the groups in columns_to_groupby
    :param sort_order: dictionary with cre_lines as keys, sorted cluster_ids as values
    :param save_dir: directory to save plot to
    :param folder: folder within save_dir to save plot to
    :param suffix: string to be appended to end of filename
    :return:
    """

    cluster_ids = np.sort(cluster_meta[cluster_meta.cre_line == cre_line].cluster_id.unique())
    n_cols = 3
    figsize = (n_cols * 4, len(cluster_ids) * 3)
    fig, ax = plt.subplots(len(cluster_ids), n_cols, figsize=figsize, sharex='col',
                           gridspec_kw={'width_ratios': [1, 1.25, 1.25]})
    ax = ax.ravel()
    for c, cluster_id in enumerate(cluster_ids):
        ax[c * 3:(c * 3) + 3] = plot_cluster_data(cluster_meta, feature_matrix, cre_line, cluster_id,
                                                  multi_session_df=multi_session_df,
                                                  columns_to_groupby=columns_to_groupby,
                                                  abbreviate_features=False, abbreviate_experience=False,
                                                  ax=ax[c * 3:(c * 3) + 3])
        ax[(c * 3) + 1].set_xlabel('')
        ax[(c * 3) + 2].set_xlabel('')
        if cre_line == 'Slc17a7-IRES2-Cre':
            ax[(c * 3) + 2].set_ylim(0, 0.025)

    # top and bottom row labels
    ax[1].set_title('Proportion relative\nto cluster average')
    ax[(c * 3) + 1].set_xlabel('Proportion')
    ax[(c * 3) + 2].set_xlabel('Time (sec)')
    ax[2].set_title('Cluster average\nomission response')

    fig.subplots_adjust(hspace=0.55, wspace=0.7)
    if cre_line == 'Sst-IRES-Cre':
        y = 0.96
    elif cre_line == 'Vip-IRES-Cre':
        y = 0.915
    else:
        y = 0.92
    fig.suptitle(get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.49, y=y, fontsize=22)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cluster_stats_cols_' + cre_line.split('-')[0] + suffix)


def plot_gap_statistic(gap_statistic, cre_lines=None, n_clusters_cre=None, tag='', save_dir=None, folder=None):

    if n_clusters_cre is None:
        n_clusters_cre = processing.get_n_clusters_cre()

    if cre_lines is None:
        cre_lines = gap_statistic.keys()

    for cre_line in cre_lines:

        suffix = cre_line + '_' + tag
        if cre_line == 'all':
            n_clusters = n_clusters_cre
            data = gap_statistic
        else:
            n_clusters = n_clusters_cre[cre_line]
            data = gap_statistic[cre_line]

        figsize = (10, 3)
        fig, ax = plt.subplots(1, 2, figsize=figsize)
        x = len(data['gap'])
        ax[0].plot(np.arange(1, x + 1), data['reference_inertia'], 'o-')
        ax[0].plot(np.arange(1, x + 1), data['ondata_inertia'], 'o-')
        ax[0].legend(['reference inertia', 'ondata intertia'], fontsize='x-small')
        ax[0].set_ylabel('Natural log of euclidean \ndistance values')
        ax[0].set_xlabel('Number of clusters')
        ax[0].axvline(x=n_clusters, ymin=0, ymax=1, linestyle='--', color='gray')

        ax[1].plot(np.arange(1, x + 1), data['gap'], 'o-')
        ax[1].set_ylabel('Gap statistic')
        ax[1].set_xlabel('Number of clusters')
        ax[1].axvline(x=n_clusters, ymin=0, ymax=1, linestyle='--', color='gray')
        ax[1].set_ylim([0, 0.3])

        if len(cre_lines) > 1:
            title = processing.get_cre_line_map(cre_line)  # get a more interpretable cell type name
            plt.suptitle(title, x=0.5, y=1)

        plt.subplots_adjust(wspace=0.4)
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, 'Gap_' + suffix)


def plot_gap_statistic_with_sem(gap_statistics, cre_lines=None, n_clusters_cre=None, tag='', save_dir=None, folder=None):

    if n_clusters_cre is None:
        n_clusters_cre = processing.get_n_clusters_cre()

    if cre_lines is None:
        cre_lines = gap_statistics.keys()

    for cre_line in cre_lines:

        suffix = cre_line + '_' + tag
        n_clusters = n_clusters_cre[cre_line]
        x = len(gap_statistics[cre_line]['gap'])

        figsize = (10, 4)
        fig, ax = plt.subplots(1, 2, figsize=figsize)

        ax[0].errorbar(x=np.arange(1, x + 1),
                       y=gap_statistics[cre_line]['reference_inertia'],
                       yerr=gap_statistics[cre_line]['reference_sem'],
                       label='reference inertia')
        ax[0].errorbar(x=np.arange(1, x + 1),
                       y=gap_statistics[cre_line]['ondata_inertia'],
                       yerr=gap_statistics[cre_line]['ondata_sem'],
                       label='ondata inertia')
        ax[0].set_ylabel('Natural log of euclidean \ndistance values')
        ax[0].set_xlabel('Number of clusters')
        ax[0].axvline(x=n_clusters, ymin=0, ymax=1, linestyle='--', color='gray')

        ax[1].errorbar(x=np.arange(1, x + 1),
                       y=gap_statistics[cre_line]['gap_mean'],
                       yerr=gap_statistics[cre_line]['gap_sem'],
                       )
        ax[1].set_ylabel('Gap statistic')
        ax[1].set_xlabel('Number of clusters')
        ax[1].axvline(x=n_clusters, ymin=0, ymax=1, linestyle='--', color='gray')

        title = processing.get_cre_line_map(cre_line)  # get a more interpretable cell type name
        plt.suptitle(title)
        plt.tight_layout()

        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, 'Gap_' + suffix, formats=['.png', '.pdf'] )


def plot_eigengap_values(eigenvalues_cre, cre_lines, n_clusters_cre=None, save_dir=None, folder=None):

    if n_clusters_cre is None:
        n_clusters_cre = processing.get_n_clusters_cre()

    for cre_line in cre_lines:
        if len(eigenvalues_cre[cre_line]) < 4:  # patchwork her.
            eigenvalues = eigenvalues_cre[cre_line][1]
        else:
            eigenvalues = eigenvalues_cre[cre_line]
        n_clusters = n_clusters_cre[cre_line]
        suffix = cre_line
        title = processing.get_cre_line_map(cre_line)  # get a more interpretable cell type name

        figsize = (10,3)
        fig, ax = plt.subplots(1, 2, figsize=figsize)
        ax[0].plot(np.arange(1, len(eigenvalues) + 1), eigenvalues, '-o')
        # ax[0].grid()
        ax[0].set_ylabel('Eigen values \n(sorted)')
        ax[0].set_xlabel('Eigen number')
        ax[0].set_xlim([0, 20])
        ax[0].axvline(x=n_clusters, ymin=0, ymax=1, linestyle='--', color='gray')

        ax[1].plot(np.arange(2, len(eigenvalues) + 1), np.diff(eigenvalues), '-o')
        ax[1].set_ylabel('Eigengap value \n(difference)')
        ax[1].set_xlabel('Eigen number')
        ax[1].set_xlim([0, 20])
        ax[1].set_ylim([0, 0.10])
        # ax[1].grid()
        ax[1].axvline(x=n_clusters, ymin=0, ymax=1, linestyle='--', color='gray')

        if len(cre_lines) > 1:
            plt.suptitle(title, x=0.5, y=1, fontsize=16)

        plt.subplots_adjust(wspace=0.4)
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, 'eigengap' + suffix)


def plot_cluster_breakdown_by_mouse_and_cohort(cre_lines, cluster_meta, save_dir=None, folder=''):
    """
    Plot cluster information for each CRE line.

    Args:
    - cre_lines (list): List of CRE lines to process.
    - cluster_meta (DataFrame): DataFrame containing cluster information.
    - base_dir (str): Base directory to save figures.
    """
    for cre_line in cre_lines:
        unique_mouse_per_cluster, unique_cluster_per_mouse, unique_project_per_cluster, unique_clusters_per_project = processing.get_cluster_info(cre_line, cluster_meta)

        figsize = (24, 3)
        fig, ax = plt.subplots(1, 4, figsize=figsize)
        ax = ax.ravel()
        unique_mouse_per_cluster.plot(kind='bar', color='grey', ax=ax[0])
        ax[0].set_xlabel('Cluster ID')
        ax[0].set_ylabel('Number of mice')
        ax[0].set_yticks(np.round(ax[0].get_yticks(), 1))

        unique_cluster_per_mouse.plot(kind='bar', color='grey', ax=ax[1])
        ax[1].set_ylabel('Number of unique \ncluster IDs')
        ax[1].set_yticks(np.round(ax[1].get_yticks(), 1))
        ax[1].set_xlabel('Mouse ID')
        if cre_line == 'Slc17a7-IRES2-Cre':
            fontsize = 9
        else:
            fontsize = 12
        ax[1].set_xticklabels(unique_cluster_per_mouse.index.values, fontsize=fontsize)

        unique_project_per_cluster.plot(kind='bar', color='grey', ax=ax[2])
        ax[2].set_ylabel('Number of unique \nproject codes')
        ax[2].set_yticks(np.round(ax[2].get_yticks(), 1))
        ax[2].set_xlabel('Cluster ID')

        unique_clusters_per_project.plot(kind='bar', color='grey', ax=ax[3])
        ax[3].set_ylabel('Number of unique \ncluster IDs')
        ax[3].set_yticks(np.round(ax[3].get_yticks(), 1))
        ax[3].set_xlabel('Project code')

        plt.subplots_adjust(hspace=0.4, wspace=0.3)
        plt.suptitle(processing.get_cre_line_map(cre_line), x=0.5, y=1.05, fontsize=22)
        if save_dir:
            fig_title = f'mouse_id_cluster_id_control_{cre_line}'
            utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder, fig_title=fig_title)


def plot_cluster_breakdown_by_mouse(cluster_meta, save_dir=None, folder=''):
    """
    Plot cluster information for each CRE line.

    Args:
    - cluster_meta (DataFrame): DataFrame containing cluster information.
    - base_dir (str): Base directory to save figures.
    """

    cre_lines = cluster_meta.cre_line.unique()
    for c, cre_line in enumerate(cre_lines):

        figsize = (12, 3)
        fig, ax = plt.subplots(1, 2, figsize=figsize)
        ax = ax.ravel()

        unique_mouse_per_cluster, unique_cluster_per_mouse, unique_project_per_cluster, unique_clusters_per_project = processing.get_cluster_info(cre_line, cluster_meta)
    
        i = 0
        unique_mouse_per_cluster.plot(kind='bar', color='grey', ax=ax[0])
        ax[i].set_xlabel('Cluster ID')
        ax[i].set_ylabel('Number of mice')
        ax[i].set_yticks(np.round(ax[i].get_yticks(), 1))
        i+=1

        unique_cluster_per_mouse.plot(kind='bar', color='grey', ax=ax[i])
        ax[i].set_ylabel('Number of unique \ncluster IDs')
        ax[i].set_yticks(np.round(ax[i].get_yticks(), 1))
        ax[i].set_xlabel('Mouse ID')
        if cre_line == 'Slc17a7-IRES2-Cre':
            fontsize = 9
        else:
            fontsize = 12
        ax[i].set_xticklabels(unique_cluster_per_mouse.index.values, fontsize=fontsize)


        plt.subplots_adjust(hspace=0.4, wspace=0.4)
        plt.suptitle(processing.get_cre_line_map(cre_line), x=0.5, y=1.05, fontsize=22)
        if save_dir:
            fig_title = f'cluster_breakdown_by_mouse_{utils.convert_cre_line_to_cell_type(cre_line)[:3]}'
            utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder, fig_title=fig_title)



def _unique_mouse_palette(n):
    """Return n perceptually-distinct colors so every mouse gets a unique color."""
    return sns.color_palette('husl', n_colors=n)


def plot_mouse_composition_per_cluster(cluster_meta, cre_lines, min_cluster_fraction=0.04,
                                       save_dir=None, folder='clustering_controls'):
    for cre_line in cre_lines:
        sub = cluster_meta[cluster_meta.cre_line == cre_line]
        # drop tiny clusters whose mouse-distribution is dominated by sampling noise
        cluster_totals = sub.cluster_id.value_counts()
        keep = cluster_totals[cluster_totals / cluster_totals.sum() >= min_cluster_fraction].index
        sub = sub[sub.cluster_id.isin(keep)]

        mouse_order = sub.mouse_id.value_counts().index.tolist()
        colors = _unique_mouse_palette(len(mouse_order))

        counts = (sub.groupby(['cluster_id', 'mouse_id']).size()
                  .unstack(fill_value=0)
                  .reindex(columns=mouse_order, fill_value=0))
        proportions = counts.div(counts.sum(axis=1), axis=0)

        figsize = (max(6, 0.6 * len(proportions)), 4)
        fig, ax = plt.subplots(figsize=figsize)
        proportions.plot(kind='bar', stacked=True, color=colors, width=0.9, ax=ax,
                         edgecolor='white', linewidth=0.3)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Cluster ID')
        ax.set_ylabel('Proportion of cells in cluster')
        ax.set_title(f'{processing.get_cre_line_map(cre_line)} \u2014 mouse composition per cluster '
                     f'(n_mice={len(mouse_order)}, clusters with \u2265{min_cluster_fraction:.0%} of cells)')
        if ax.get_legend() is not None:
            ax.get_legend().remove()  # too many mice to legend usefully
        sns.despine(ax=ax)
        plt.tight_layout()
        if save_dir:
            utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder,
                              fig_title=f'mouse_composition_per_cluster_{cre_line}')


def plot_mouse_cluster_heatmap(cluster_meta, cre_lines,
                               area_col='targeted_structure', depth_col='binned_depth',
                               save_dir=None, folder='clustering_controls'):

    from scipy.stats import chi2_contingency
    from scipy.stats import chi2 as chi2_dist

    for cre_line in cre_lines:
        sub = cluster_meta[cluster_meta.cre_line == cre_line].copy()
        sub = sub.dropna(subset=[area_col, depth_col, 'mouse_id', 'cluster_id'])
        cluster_ids = sorted(sub.cluster_id.unique())

        # Order mice by dominant cluster for nicer block structure
        counts = (sub.groupby(['mouse_id', 'cluster_id']).size()
                  .unstack(fill_value=0)
                  .reindex(columns=cluster_ids, fill_value=0))
        row_normed = counts.div(counts.sum(axis=1), axis=0)
        # sort mice by their argmax cluster, then by max value
        mouse_order = (row_normed.assign(_argmax=row_normed.values.argmax(axis=1),
                                          _max=row_normed.max(axis=1))
                       .sort_values(['_argmax', '_max'], ascending=[True, False])
                       .drop(columns=['_argmax', '_max'])
                       .index.tolist())
        row_normed = row_normed.loc[mouse_order]

        # Stratified chi-square: sum chi2 stats and dof across (area, depth) strata
        chi2_total, dof_total, n_strata_used = 0.0, 0, 0
        for (a, d), stratum in sub.groupby([area_col, depth_col]):
            ct = (stratum.groupby(['mouse_id', 'cluster_id']).size()
                  .unstack(fill_value=0))
            # drop empty rows/cols and require >=2 of each so test is defined
            ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                continue
            chi2_s, _, dof_s, _ = chi2_contingency(ct.values)
            chi2_total += chi2_s
            dof_total += dof_s
            n_strata_used += 1
        p_pooled = chi2_dist.sf(chi2_total, dof_total) if dof_total > 0 else np.nan

        figsize = (max(6, 0.5 * len(cluster_ids)), max(4, 0.18 * len(mouse_order)))
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(row_normed, cmap='magma', vmin=0, vmax=row_normed.values.max(),
                    cbar_kws={'label': "Frac. of mouse's cells"}, ax=ax)
        ax.set_xlabel('Cluster ID')
        ax.set_ylabel('Mouse ID')
        ax.set_title(f'{processing.get_cre_line_map(cre_line)} \u2014 mouse x cluster (row-normalized)\n'
                     f'stratified chi-square (within area x depth): chi2={chi2_total:.1f}, '
                     f'dof={dof_total}, p={p_pooled:.2e}, n_strata={n_strata_used}')
        plt.tight_layout()
        if save_dir:
            utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder,
                              fig_title=f'mouse_cluster_heatmap_{cre_line}')


def _cluster_palette(cluster_ids):
    """Discrete color per cluster_id; stable across plots."""
    palette = sns.color_palette('tab20', n_colors=max(len(cluster_ids), 20))
    return {c: palette[i % len(palette)] for i, c in enumerate(cluster_ids)}


def plot_cluster_composition_per_mouse(cluster_meta, cre_lines,
                                       save_dir=None, folder='clustering_controls'):
    for cre_line in cre_lines:
        sub = cluster_meta[cluster_meta.cre_line == cre_line].copy()
        sub = sub.dropna(subset=['mouse_id', 'cluster_id'])

        # mouse order: most cells -> least cells (left = most reliable distributions)
        mouse_order = sub.mouse_id.value_counts().index.tolist()
        cluster_ids = sorted(sub.cluster_id.unique())
        cluster_to_color = _cluster_palette(cluster_ids)

        counts = (sub.groupby(['mouse_id', 'cluster_id']).size()
                  .unstack(fill_value=0)
                  .reindex(index=mouse_order, fill_value=0)
                  .reindex(columns=cluster_ids, fill_value=0))
        proportions = counts.div(counts.sum(axis=1), axis=0)

        figsize = (max(8, 0.3 * len(mouse_order)), 4.5)
        fig, ax = plt.subplots(figsize=figsize)
        proportions.plot(kind='bar', stacked=True,
                         color=[cluster_to_color[c] for c in proportions.columns],
                         width=0.92, ax=ax, edgecolor='white', linewidth=0.2)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Mouse ID')
        ax.set_ylabel("Proportion of mouse's cells")
        ax.set_title(f'{processing.get_cre_line_map(cre_line)} \u2014 cluster composition per mouse '
                     f'(n_mice={len(mouse_order)})')
        ax.tick_params(axis='x', rotation=90, labelsize=7)
        ax.legend(title='Cluster', bbox_to_anchor=(1.01, 1), loc='upper left',
                  fontsize=8, ncol=1, frameon=False)
        sns.despine(ax=ax)
        plt.tight_layout()
        if save_dir:
            utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder,
                              fig_title=f'cluster_composition_per_mouse_{cre_line}')



def plot_cluster_composition_per_mouse_all_cell_types(cluster_meta, cre_lines,
                                                      save_dir=None, folder='clustering_controls'):
    sub_all = cluster_meta.dropna(subset=['mouse_id', 'cluster_id', 'cre_line'])

    # master palette: one color per cluster_id, shared across all cell types
    all_cluster_ids = sorted(sub_all.cluster_id.unique())
    master_palette = sns.color_palette('tab20', n_colors=max(len(all_cluster_ids), 20))
    master_color = {c: master_palette[i % len(master_palette)] for i, c in enumerate(all_cluster_ids)}

    # build per-panel data: sort mice by project_code, then by descending total cells
    panel_data = {}
    for cre_line in cre_lines:
        s = sub_all[sub_all.cre_line == cre_line]
        if len(s) == 0:
            continue
        cluster_ids = sorted(s.cluster_id.unique())
        mouse_meta = (s.groupby('mouse_id')
                      .agg(project_code=('project_code', lambda x: x.mode().iat[0]),
                           n_cells=('cluster_id', 'size'))
                      .sort_values(['project_code', 'n_cells'], ascending=[True, False]))
        mouse_order = mouse_meta.index.tolist()
        counts = (s.groupby(['mouse_id', 'cluster_id']).size()
                  .unstack(fill_value=0)
                  .reindex(index=mouse_order, fill_value=0)
                  .reindex(columns=cluster_ids, fill_value=0))
        proportions = counts.div(counts.sum(axis=1), axis=0)
        panel_data[cre_line] = (proportions, cluster_ids, mouse_order, mouse_meta)

    if not panel_data:
        print('no data to plot')
        return

    height_ratios = [max(2.0, 0.18 * len(v[2])) for v in panel_data.values()]
    fig, axes = plt.subplots(len(panel_data), 1,
                             figsize=(5, sum(height_ratios)),
                             gridspec_kw={'height_ratios': height_ratios},
                             squeeze=False)
    axes = axes[:, 0]

    for ax, (cre_line, (proportions, cluster_ids, mouse_order, mouse_meta)) in zip(axes, panel_data.items()):
        y_pos = np.arange(len(mouse_order))
        left = np.zeros(len(mouse_order))
        for c in cluster_ids:
            widths = proportions[c].values
            ax.barh(y_pos, widths, left=left, height=0.85,
                    color=master_color[c], edgecolor='white', linewidth=0.2,
                    label=f'Cluster {c}')
            left += widths

        # y-tick labels: "mouse_id (project_code)"
        labels = [f'{m} ({mouse_meta.loc[m, "project_code"]})' for m in mouse_order]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=6)
        ax.invert_yaxis()

        # faint horizontal separators between project_code groups
        pcs = mouse_meta['project_code'].values
        for i in range(1, len(pcs)):
            if pcs[i] != pcs[i - 1]:
                ax.axhline(i - 0.5, color='k', lw=0.4, alpha=0.3)

        ax.set_xlim(0, 1)
        ax.set_xlabel("Proportion of mouse's cells")
        ax.set_ylabel('Mouse ID (project)')
        ax.set_title(f'{processing.get_cre_line_map(cre_line)} (n_mice={len(mouse_order)})',
                     fontsize=10, loc='left')
        ax.legend(title='Cluster', bbox_to_anchor=(1.01, 1), loc='upper left',
                  fontsize=6, ncol=1, frameon=False)
        sns.despine(ax=ax)

    plt.tight_layout()
    if save_dir:
        figsize = fig.get_size_inches()
        utils.save_figure(fig, tuple(figsize), save_dir=save_dir, folder=folder,
                          fig_title='cluster_composition_per_mouse_all_cell_types')


def plot_cluster_composition_per_mouse_within_depth(cluster_meta, cre_lines,
                                                    depth_col='binned_depth',
                                                    save_dir=None, folder='clustering_controls'):
    for cre_line in cre_lines:
        sub = cluster_meta[cluster_meta.cre_line == cre_line].copy()
        sub = sub.dropna(subset=[depth_col, 'mouse_id', 'cluster_id'])

        cluster_ids = sorted(sub.cluster_id.unique())
        depths = sorted(sub[depth_col].unique())
        cluster_to_color = _cluster_palette(cluster_ids)

        # global mouse order across panels (by total cells), so x-positions are stable
        global_mouse_order = sub.mouse_id.value_counts().index.tolist()

        n_panels = len(depths)
        figsize = (max(7, 0.3 * len(global_mouse_order)), 2.8 * n_panels)
        fig, axes = plt.subplots(n_panels, 1, figsize=figsize, sharex=False, squeeze=False)
        axes = axes[:, 0]

        for i, depth in enumerate(depths):
            ax = axes[i]
            stratum = sub[sub[depth_col] == depth]
            mice_here = stratum.mouse_id.unique()
            mouse_order = [m for m in global_mouse_order if m in mice_here]
            if len(mouse_order) == 0:
                ax.set_visible(False)
                continue
            counts = (stratum.groupby(['mouse_id', 'cluster_id']).size()
                      .unstack(fill_value=0)
                      .reindex(index=mouse_order, fill_value=0)
                      .reindex(columns=cluster_ids, fill_value=0))
            proportions = counts.div(counts.sum(axis=1), axis=0)
            proportions.plot(kind='bar', stacked=True,
                             color=[cluster_to_color[c] for c in proportions.columns],
                             width=0.92, ax=ax, edgecolor='white', linewidth=0.2,
                             legend=(i == 0))
            ax.set_ylim(0, 1)
            ax.set_title(f'depth={depth} (n_mice={len(mouse_order)})', fontsize=10)
            ax.set_xlabel('Mouse ID' if i == n_panels - 1 else '')
            ax.set_ylabel("Prop. of mouse's cells")
            ax.tick_params(axis='x', rotation=90, labelsize=7)
            sns.despine(ax=ax)
            if i == 0:
                ax.legend(title='Cluster', bbox_to_anchor=(1.01, 1), loc='upper left',
                          fontsize=8, ncol=1, frameon=False)

        fig.suptitle(f'{processing.get_cre_line_map(cre_line)} \u2014 cluster composition per mouse, within depth',
                     y=1.005, fontsize=14)
        plt.tight_layout()
        if save_dir:
            utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder,
                              fig_title=f'cluster_composition_per_mouse_within_depth_{cre_line}')






def plot_fraction_cells_per_cluster_per_location_horiz(cluster_meta, save_dir=None, folder=None):
    if 'location' not in cluster_meta.keys():
        cluster_meta = processing.add_location_column(cluster_meta, columns_to_groupby=['targeted_structure', 'layer'])

    n_cells = \
        cluster_meta.groupby(['cre_line', 'location', 'cluster_id']).count().rename(columns={'labels': 'n_cells'})[
            ['n_cells']]
    total_cells = cluster_meta.groupby(['cre_line', 'location']).count().rename(columns={'labels': 'total_cells'})[
        ['total_cells']]
    fraction_cells = n_cells.reset_index().merge(total_cells.reset_index(), on=['cre_line', 'location'])
    fraction_cells['fraction_cells'] = fraction_cells.n_cells / fraction_cells.total_cells

    locations = ['VISp_upper', 'VISl_upper', 'VISp_lower', 'VISl_lower']
    cre_lines = np.sort(fraction_cells.cre_line.unique())[::-1]

    for cre_line in cre_lines:
        cre_data = fraction_cells[fraction_cells.cre_line == cre_line]
        cluster_ids = np.sort(cre_data.cluster_id.unique())
        if cre_line == 'Sst-IRES-Cre':
            figsize = (2 * len(cluster_ids), 2)
        elif cre_line == 'Vip-IRES-Cre':
            figsize = (1.5 * len(cluster_ids), 2)
        else:
            figsize = ((0.75 * 2) * len(cluster_ids), 2)
        fig, ax = plt.subplots(1, 4, figsize=figsize, sharey=True)
        for i, location in enumerate(locations):
            data = cre_data[cre_data.location == location]
            ax[i].vlines(x=data.cluster_id.values, ymin=0, ymax=data.fraction_cells.values)
            ax[i].scatter(x=data.cluster_id.values, y=data.fraction_cells.values, color='k')
            ax[i].set_title(get_abbreviated_location(location, abbrev_layer=False))
            ax[i].set_xlim(0, len(cluster_ids) + 1)
            ax[i].set_xticks(np.arange(1, len(cluster_ids) + 1, 1))
            ax[i].set_xticklabels(np.arange(0, len(cluster_ids), 1) + 1)
            ax[i].set_xlabel('cluster ID')
        ax[0].set_ylabel('fraction cells')
        #         fig.suptitle(processing.get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.52, y=1.02)
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, 'fraction_cells_per_cluster_horiz_' + cre_line[:3])


def plot_fraction_cells_per_cluster_per_location_vert(cluster_meta, save_dir=None, folder=None):
    if 'location' not in cluster_meta.keys():
        cluster_meta = processing.add_location_column(cluster_meta,
                                                      columns_to_groupby=['targeted_structure', 'layer'])

    n_cells = \
        cluster_meta.groupby(['cre_line', 'location', 'cluster_id']).count().rename(columns={'labels': 'n_cells'})[
            ['n_cells']]
    total_cells = cluster_meta.groupby(['cre_line', 'location']).count().rename(columns={'labels': 'total_cells'})[
        ['total_cells']]
    fraction_cells = n_cells.reset_index().merge(total_cells.reset_index(), on=['cre_line', 'location'])
    fraction_cells['fraction_cells'] = fraction_cells.n_cells / fraction_cells.total_cells

    locations = ['VISp_upper', 'VISl_upper', 'VISp_lower', 'VISl_lower']
    cre_lines = np.sort(fraction_cells.cre_line.unique())[::-1]

    for cre_line in cre_lines:
        cre_data = fraction_cells[fraction_cells.cre_line == cre_line]
        cluster_ids = np.sort(cre_data.cluster_id.unique())
        if cre_line == 'Sst-IRES-Cre':
            figsize = (8, 1 * len(cluster_ids))
        elif cre_line == 'Vip-IRES-Cre':
            figsize = (8, 0.7 * len(cluster_ids))
        else:
            figsize = (8, 0.75 * len(cluster_ids))
        fig, ax = plt.subplots(2, 2, figsize=figsize, sharex=True)
        ax = ax.ravel()
        for i, location in enumerate(locations):
            data = cre_data[cre_data.location == location]
            ax[i].hlines(y=data.cluster_id.values, xmin=0, xmax=data.fraction_cells.values)
            ax[i].scatter(y=data.cluster_id.values, x=data.fraction_cells.values, color='k')
            ax[i].set_title(get_abbreviated_location(location, abbrev_layer=False))
            ax[i].set_ylim(0, len(cluster_ids) + 1)
            ax[i].set_yticks(np.arange(1, len(cluster_ids) + 1, 1))
            ax[i].set_yticklabels(np.arange(0, len(cluster_ids), 1) + 1)
            ax[i].invert_yaxis()
        ax[2].set_xlabel('fraction cells')
        ax[3].set_xlabel('fraction cells')
        ax[0].set_ylabel('cluster ID')
        ax[2].set_ylabel('cluster ID')
        fig.tight_layout()
        fig.suptitle(processing.get_cell_type_for_cre_line(cre_line, cluster_meta), x=0.54, y=1.02)
        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, 'fraction_cells_per_cluster_vert_' + cre_line[:3])


def plot_proportion_cells_area_depth_pie_chart(cluster_meta, save_dir=None, folder=None):
    colors = sns.color_palette('Greys', 10)

    figsize = (15, 15)
    fig, ax = plt.subplots(3, 4, figsize=figsize)
    ax = ax.ravel()
    i = 0
    for cre_line in get_cre_lines(cluster_meta):
        for area in ['VISp', 'VISl']:
            for layer in ['upper', 'lower']:
                cells = cluster_meta[(cluster_meta.targeted_structure == area) & (cluster_meta.layer == layer) & (cluster_meta.cre_line == cre_line)]

                total = len(cells.index.unique())

                cluster_cells = cells.groupby('cluster_id').count()[['labels']].rename(columns={'labels': 'n_cells'})
                cluster_cells['fraction'] = cluster_cells.n_cells / total
                cluster_cells = cluster_cells.reset_index()

                ax[i].pie(cluster_cells.fraction, labels=cluster_cells.cluster_id, autopct='%.f%%', colors=colors)
                ax[i].set_title(cre_line + '\n' + area + '-' + layer)
                i += 1
    fig.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'proportion_cells_pie_chart')


def plot_proportion_cells_per_depth_pie_chart(cluster_meta, save_dir=None, folder=None):
    colors = sns.color_palette('Greys', 10)

    figsize = (15, 15)
    fig, ax = plt.subplots(3, 4, figsize=figsize)
    ax = ax.ravel()
    i = 0
    for cre_line in get_cre_lines(cluster_meta):
        for binned_depth in np.sort(cluster_meta.binned_depth.unique()):
            cells = cluster_meta[(cluster_meta.binned_depth == binned_depth) & (cluster_meta.cre_line == cre_line)]

            total = len(cells.index.unique())

            cluster_cells = cells.groupby('cluster_id').count()[['labels']].rename(columns={'labels': 'n_cells'})
            cluster_cells['fraction'] = cluster_cells.n_cells / total
            cluster_cells = cluster_cells.reset_index()

            ax[i].pie(cluster_cells.fraction, labels=cluster_cells.cluster_id, autopct='%.f%%', colors=colors)
            ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line) + '\n' + str(binned_depth)+'um')
            i += 1
    fig.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'proportion_cells_pie_chart_depths')


def plot_cluster_proportion_pie_legends(save_dir=None, folder=None):
    # cluster types
    cluster_types = processing.get_cluster_types()

    fake_data = pd.DataFrame()
    fake_data['cluster_id'] = np.arange(0, len(cluster_types), 1)
    fake_data['fraction'] = np.repeat(100 / len(cluster_types), len(cluster_types))
    fake_data['cluster_type'] = processing.get_cluster_types()
    fake_data = fake_data.merge(processing.get_cluster_type_color_df(), on='cluster_type')

    figsize = (5, 5)
    fig, ax = plt.subplots(figsize=figsize)
    wedges, texts = ax.pie(fake_data.fraction.values, radius=1, wedgeprops=dict(width=0.4, edgecolor='w'),
                           colors=fake_data.cluster_type_color.values, labels=fake_data.cluster_type.values)
    ax.legend(bbox_to_anchor=(1.5, 1), fontsize='small')
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cluster_proportions_cluster_types_legend')

    # experience_levels
    experience_levels = utils.get_experience_levels()
    exp_colors = utils.get_experience_level_colors()

    fake_data = pd.DataFrame()
    fake_data['cluster_id'] = np.arange(0, len(experience_levels), 1)
    fake_data['fraction'] = np.repeat(100 / len(experience_levels), len(experience_levels))
    fake_data['dominant_experience_level'] = experience_levels
    fake_data['exp_level_colors'] = exp_colors

    figsize = (5, 5)
    fig, ax = plt.subplots(figsize=figsize)
    wedges, texts = ax.pie(fake_data.fraction.values, radius=1, wedgeprops=dict(width=0.4, edgecolor='w'),
                           colors=fake_data.exp_level_colors.values, labels=fake_data.dominant_experience_level.values)
    ax.legend(bbox_to_anchor=(1.5, 1), fontsize='small')

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cluster_proportions_exp_levels_legend')


def plot_cluster_proportions_for_location(location_fractions, cre_line, location, ax=None, save_dir=None, folder=None):
    data = location_fractions[(location_fractions.cre_line == cre_line) & (location_fractions.location == location)]
    data = data.sort_values(by='cluster_id')
    if ax is None:
        figsize = (5, 5)
        fig, ax = plt.subplots()
    wedges, texts = ax.pie(data.fraction.values, radius=1, colors=data.cluster_type_color.values,
                           labels=data.cluster_id.values, textprops=dict(fontsize=12, color='k'),
                           wedgeprops=dict(width=0.4, edgecolor='w'))

    wedges, texts = ax.pie(data.fraction.values, radius=0.6, colors=data.exp_level_color.values,
                           #                                    autopct=lambda p: '{:.2f}'.format(p/100),
                           labels=np.round(data.fraction.values, 2), rotatelabels=True,
                           labeldistance=1, textprops=dict(fontsize=12, color='w'),
                           wedgeprops=dict(width=0.3, edgecolor='w'))
    ax.set_title(get_abbreviated_location(location, abbrev_layer=False))
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, cre_line[:3] + '_' + location)

#
# def plot_cluster_proportions_for_location(location_fractions, cre_line, location, ax=None, save_dir=None, folder=None):
#
#     data = location_fractions[(location_fractions.cre_line==cre_line)&(location_fractions.location==location)]
#     data = data.sort_values(by=['location', 'cluster_type'])
#     # data = data.sort_values(by='cluster_id')
#     if ax is None:
#         figsize = (5,5)
#         fig, ax = plt.subplots()
#     wedges, texts = ax.pie(data.fraction.values, radius=1, colors=data.cluster_type_color.values,
#                                    labels=data.cluster_id.values, textprops=dict(fontsize=12, color='k'),
#                                    wedgeprops=dict(width=0.4, edgecolor='w'))
#
#     wedges, texts = ax.pie(data.fraction.values, radius=0.6, colors=data.exp_level_color.values,
#                                    labels=np.round(data.fraction.values,2), rotatelabels=True,
#                                    labeldistance=1, textprops=dict(fontsize=12, color='w'),
#                                    wedgeprops=dict(width=0.3, edgecolor='w'))
#     ax.set_title(get_abbreviated_location(location, abbrev_layer=False))
#     if save_dir:
#         utils.save_figure(fig, figsize, plot_save_dir, folder, cre_line[:3]+'_'+location)


def plot_cluster_proportion_donut_for_location(location_fractions, cre_line, location, use_exp_mod_continuous=False,
                                               ax=None, save_dir=None, folder=None):
    """
    Create 2 tiered donut plot with fraction of cells per cluster as wedge size, color of outer ring indicating
    feature preference of each cluster, and color of inner ring indicating either the dominant experience level
    or a continuous measure of experience modulation computed as the difference of novel session to average of F and N>1 over the sum
    :param location_fractions:
    :param cre_line:
    :param location:
    :param ax:
    :param save_dir:
    :param folder:
    :return:
    """
    data = location_fractions[(location_fractions.cre_line == cre_line) & (location_fractions.location == location)]
    data = data.sort_values(by=['location', 'cluster_type'])
    if ax is None:
        figsize = (5, 5)
        fig, ax = plt.subplots()
    wedges, texts = ax.pie(data.fraction.values, radius=1, colors=data.cluster_type_color.values,
                           labels=data.cluster_id.values, textprops=dict(fontsize=12, color='k'),
                           wedgeprops=dict(width=0.4, edgecolor='w'))

    if use_exp_mod_continuous:
        # experience modulation as continual variable
        wedges, texts = ax.pie(data.fraction.values, radius=0.6, colors=data.exp_mod_color.values,
                               labels=np.round(data.fraction.values, 2), rotatelabels=True,
                               labeldistance=1, textprops=dict(fontsize=12, color='w'),
                               wedgeprops=dict(width=0.3, edgecolor='w'))

    else:
        # dominant experience level
        wedges, texts = ax.pie(data.fraction.values, radius=0.6, colors=data.exp_level_color.values,
                               labels=np.round(data.fraction.values, 2), rotatelabels=True,
                               labeldistance=1, textprops=dict(fontsize=12, color='w'),
                               wedgeprops=dict(width=0.3, edgecolor='w'))

    # if using dominant experience level, reduce alpha of everything other than Novel 1
    if use_exp_mod_continuous == False:
        for i, exp_level in enumerate(data.dominant_experience_level.values):
            if exp_level != 'Novel 1':
                wedges[i].set_alpha(0.3)

    ax.set_title(get_abbreviated_location(location, abbrev_layer=False))
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, cre_line[:3] + '_' + location)


def plot_cluster_proportion_donuts_all_locations(location_fractions, cluster_metrics, use_exp_mod_continuous=False,
                                                 save_dir=None, folder=None):
    """
    Generate and save donut plots with feature preference and experience level preference for each cluster for all cre lines & locations
    Will either use dominant experience level, or a continuous metric of experience modulation
    computed as the difference of novel session to average of F and N>1 over the sum
    :param location_fractions:
    :param cluster_metrics:
    :param use_exp_mod_continuous:
    :param save_dir:
    :param folder:
    :return:
    """
    locations = ['VISp_upper', 'VISl_upper', 'VISp_lower', 'VISl_lower']
    cre_lines = get_cre_lines(location_fractions)

    for cre_line in cre_lines:
        figsize = (8, 8)
        fig, ax = plt.subplots(2, 2, figsize=figsize)
        ax = ax.ravel()
        for i, location in enumerate(locations):
            plot_cluster_proportion_donut_for_location(location_fractions, cre_line, location, use_exp_mod_continuous=use_exp_mod_continuous,
                                                       ax=ax[i], save_dir=None, folder=None)
            ax[i].set_title(location)
        fig.suptitle(get_cell_type_for_cre_line(cre_line), x=0.5, y=1.1)
        fig.tight_layout()
        if save_dir:
            if use_exp_mod_continuous:
                suffix = '_continuous_exp_mod'
            else:
                suffix = '_pref_exp_level'
            utils.save_figure(fig, figsize, save_dir, folder, 'cluster_proportions_per_location_' + cre_line[:3] + suffix)


def plot_cell_counts_per_location(cluster_meta, save_dir=None, folder=None, ax=None):
    """
    Barplot of the number of cells for each area and depth for each cre line

    :param cluster_meta:
    :param save_dir:
    :param folder:
    :param ax:
    :return:
    """
    if 'location' not in cluster_meta.keys():
        cluster_meta = processing.add_location_column(cluster_meta,
                                                      columns_to_groupby=['targeted_structure', 'layer'])

    n_cells = cluster_meta.groupby(['cre_line', 'location', 'cluster_id']).count().rename(columns={'labels': 'n_cells'})[['n_cells']]
    total_cells = cluster_meta.groupby(['cre_line', 'location']).count().rename(columns={'labels': 'total_cells'})[['total_cells']]
    fraction_cells = n_cells.reset_index().merge(total_cells.reset_index(), on=['cre_line', 'location'])
    fraction_cells['fraction_cells'] = fraction_cells.n_cells / fraction_cells.total_cells

    data = total_cells.reset_index()
    locations = np.sort(data.location.unique())[::-1]
    cre_lines = np.sort(data.cre_line.unique())[::-1]
    if ax is None:
        figsize = (6, 4)
        fig, ax = plt.subplots(figsize=figsize)
        ax = sns.barplot(data=data, x='cre_line', y='total_cells', hue='location',
                         order=cre_lines, hue_order=locations, palette=sns.color_palette('Paired'), ax=ax)
        ax.set_xticklabels([get_cell_type_for_cre_line(cre_line, cluster_meta) for cre_line in cre_lines],
                           rotation=45)
        ax.set_xlabel('')
        ax.set_ylabel('# cells per location')
        ax.legend(fontsize='small', title_fontsize='small')
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'n_cells_per_location')
    return ax


def plot_experience_modulation(coding_score_metrics, metric='experience_modulation',
                               title='Novelty modulation', save_dir=None, folder='', suffix=''):
    """
    Plot the experience modulation metric for different clusters.

    Parameters:
    - coding_score_metrics (DataFrame): DataFrame containing the coding score metrics.
    - metric (str): The metric to use for plotting, Default is 'experience_modulation'.
    - save_dir (str): Directory to save the plot. If None, the plot is not saved.
    - folder (str): Folder name within save_dir to save the plot. Ignored if save_dir is None.

    Returns:
    - fig, ax: The matplotlib figure and axis objects for the plot.
    """
    cell_types = utils.get_cell_types()
    cell_type_colors = utils.get_cell_type_colors()
    xorder = np.sort(coding_score_metrics.cluster_id.unique())

    if (metric == 'exp_mod_direction') or (metric == 'experience_modulation'):
        ylabel = '<- Familiar --- Novel ->'
        title = 'Novelty modulation'
    elif metric == 'exp_mod_persistence':
        ylabel = '<- Transient --- Persistent ->'
        title = 'Novelty coding persistence'
    else:
        ylabel = metric
        title = metric

    if 'filtered' in suffix: 
        figsize = (7, 3)
    else:
        figsize = (9, 3)
    fig, ax = plt.subplots(figsize=figsize)
    ax = sns.boxplot(data=coding_score_metrics, x='cluster_id', y=metric, order=xorder,
                     hue='cell_type', hue_order=cell_types, palette=cell_type_colors,
                     showfliers=False, width=0.7, boxprops=dict(alpha=.7), ax=ax)
    ax.set_title(title)
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel(ylabel)
    ax.spines[['right', 'top']].set_visible(False)
    ax.axhline(y=0, xmin=0, xmax=1, linestyle='--', color='gray', linewidth=0.8)
    ax.legend(bbox_to_anchor=(1, 1), fontsize='xx-small', title_fontsize='xx-small')

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'fraction_cells_per_cluster_per_cre_per_layer'+suffix)

    return ax


def plot_cluster_depth_distribution_by_cre_lines(cluster_meta, location, metric, cluster_order=None, horiz=True,
                                                 ylabel='Fraction cells', save_dir=None, folder=''):
    """
    Plot the data for each CRE line.

    Parameters:
    - n_cells_table (DataFrame): DataFrame containing the cell data.
    - metric (str): The metric to use for plotting
    - xorder (array-like): Order of the x-axis.
    - hue (str): Hue for the plot.
    - hue_order (array-like): Order of the hue.
    - significance_col (str): Column indicating significance.
    - save_dir (str): Directory to save the plot. If None, the plot is not saved.
    - folder (str): Folder name within save_dir to save the plot. Ignored if save_dir is None.

    Returns:
    - fig, ax: The matplotlib figure and axis objects for the plot.
    """

    n_cells_table = processing.get_cluster_proportion_stats_for_locations(cluster_meta, location=location)
    n_cells_table = n_cells_table.reset_index()

    if cluster_order is not None:
        xorder = cluster_order
    else:
        xorder = np.sort(n_cells_table.cluster_id.unique())
    significance_col = 'bh_significant'

    hue = location
    if hue == 'binned_depth':
        hue_order = np.sort(n_cells_table[hue].unique())
    else:
        hue_order = np.sort(n_cells_table[hue].unique())[::-1]

    if 'n_cells' in metric:
        sharey = False
    else:
        sharey = True
    if len(hue_order)>2:
        palette = sns.color_palette('gray', 6)
        fontsize = 9
    else:
        palette = 'gray'
        fontsize = 'xx-small'

    figsize = (6, 5)
    if horiz:
        fig, ax = plt.subplots(3, 1, figsize=figsize, sharey=sharey, sharex=True)
    else:
        fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True, sharex=False)
    for i, cre_line in enumerate(utils.get_cre_lines()):
        cre_data = n_cells_table[n_cells_table.cre_line == cre_line]

        if horiz:
            ax[i] = sns.barplot(data=cre_data, x='cluster_id', order=xorder, y=metric,
                            hue=hue, hue_order=hue_order, palette=palette, width=0.7, ax=ax[i])
            ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line))
        else:
            ax[i] = sns.barplot(data=cre_data, y='cluster_id', order=xorder, x=metric, orient='h',
                            hue=hue, hue_order=hue_order, palette=palette, width=0.7, ax=ax[i])
            ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3])
        ax[i].get_legend().remove()
        ax[i].set_ylabel('')
        ax[i].set_xlabel('')


        for x_loc, cluster_id in enumerate(xorder): 
            cre_cluster_data = cre_data[cre_data['cluster_id']==cluster_id]
            if cre_cluster_data[significance_col].any():
                y_loc = cre_cluster_data[metric].max()-0.015
                if horiz:
                    ax[i].text(x_loc, y_loc, '*', fontsize=24, color=sns.color_palette()[3],
                                horizontalalignment='center', verticalalignment='center')
                else:
                    ax[i].text(y_loc+0.015, x_loc, '*', fontsize=24, color=sns.color_palette()[3],
                               horizontalalignment='left', verticalalignment='top')
    if horiz:
        ax[1].set_ylabel(ylabel)
        ax[i].set_xlabel('Cluster ID')
        ax[0].legend(bbox_to_anchor=(1.1, 0.8), fontsize=fontsize, title_fontsize=fontsize)
        suffix = '_horiz'
    else:
        ax[1].set_xlabel(ylabel)
        ax[0].set_ylabel('Cluster ID')
        ax[i].legend(bbox_to_anchor=(1.1, 0.8), fontsize=fontsize, title_fontsize=fontsize)
        suffix = '_vert'
    sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)


    plt.subplots_adjust(hspace=0.5, wspace=0.4)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, metric+'_'+location+suffix)

    return ax


def plot_cluster_depth_distribution_by_cre_line_separately(cluster_meta, location, cluster_order=None, horiz=True, size_threshold=None,
                                                            metric='fraction_cells_location', ylabel='Fraction cells',
                                                            legend_title='', save_dir=None, folder=''):
    """
    Barplot of fraction or number of cells in each cluster within each cre line,
    with separate figures for each cre line
    (in contrast with 'plot_cluster_depth_distribution_by_cre_lines' function which plots all cre in same figure)

    Parameters:
    - cluster_meta (DataFrame): DataFrame containing cell metadata, including 'cluster_id', 'layer', 'targeted_structure', etc
    - location (str): column in cluster_meta to compute fraction or number of cells across, such as 'layer', 'targeted_structure', 'binned_depth'
    - metric (str): The metric to use for plotting on y axis, can be 'fraction_cells_location', or 'n_cells_location'
    - save_dir (str): Directory to save the plot. If None, the plot is not saved.
    - folder (str): Folder name within save_dir to save the plot. Ignored if save_dir is None.

    Returns:
    - fig, ax: The matplotlib figure and axis objects for the plot.
    """

    n_cells_table = processing.get_cluster_proportion_stats_for_locations(cluster_meta, location=location)
    n_cells_table = n_cells_table.reset_index()
    if size_threshold is not None:
        n_cells_table = n_cells_table[n_cells_table['n_cells_cluster'] >= size_threshold]

    hue = location
    hue_order = np.sort(n_cells_table[hue].unique())[::-1]

    if hue == 'binned_depth':
        hue_order = np.sort(n_cells_table[hue].unique())
    else:
        hue_order = np.sort(n_cells_table[hue].unique())[::-1]

    significance_col = 'bh_significant'

    if len(hue_order)>2:
        palette = sns.color_palette('gray', 6)
        fontsize = 9
    else:
        palette = 'gray'
        fontsize = 'xx-small'

    # generate plot per cre line
    for i, cre_line in enumerate(utils.get_cre_lines()):

        cre_data = n_cells_table[n_cells_table.cre_line == cre_line]
        if cluster_order is not None:
            order = cluster_order
        else:
            # sort by cluster size
            order = cre_data.drop_duplicates('cluster_id').sort_values(by='fraction_cells_cluster', ascending=False).cluster_id.values

        # fraction of cells per cluster
        if horiz:
            figsize = (0.5 * len(order), 2)
            fig, ax = plt.subplots(figsize=figsize)

            ax = sns.barplot(data=cre_data, x='cluster_id', order=order, y=metric,
                        hue=hue, hue_order=hue_order, palette=palette, width=0.7, ax=ax)
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Cluster ID')

            # significance
            for x_loc, cluster_id in enumerate(order):
                cre_cluster_data = cre_data[cre_data['cluster_id']==cluster_id]
                if cre_cluster_data[significance_col].any():
                    y_loc = cre_cluster_data[metric].max()
                    ax.text(x_loc, y_loc, '*', fontsize=24, color=sns.color_palette()[3],
                                horizontalalignment='center', verticalalignment='center')
            ax.legend(loc='upper right', fontsize=fontsize, title_fontsize=fontsize, title=legend_title)
        else: 
            figsize = (2, 1 * len(order))
            fig, ax = plt.subplots(figsize=figsize)

            ax = sns.barplot(data=cre_data, y='cluster_id', order=order, x=metric, orient='h',
                        hue=hue, hue_order=hue_order, palette=palette, width=0.7, ax=ax)
            ax.set_ylabel('Cluster ID')
            ax.set_xlabel(ylabel)

            # significance
            for y_loc, cluster_id in enumerate(order):
                cre_cluster_data = cre_data[cre_data['cluster_id']==cluster_id]
                if cre_cluster_data[significance_col].any():
                    x_loc = cre_cluster_data[metric].max()+0.02
                    ax.text(x_loc, y_loc, '*', fontsize=24, color=sns.color_palette()[3],
                                horizontalalignment='center', verticalalignment='top')
            ax.legend(loc='lower right', fontsize=fontsize, title_fontsize=fontsize, title=legend_title)

    

        ax.set_title(utils.convert_cre_line_to_cell_type(cre_line))
       
        sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, metric+'_'+location+'_'+cre_line.split('-')[0])


def plot_number_mice_per_cluster(cluster_meta, save_dir=None, folder=None):
    n_mice = cluster_meta.groupby(['cre_line', 'cluster_id', 'mouse_id']).count().reset_index().groupby(['cre_line', 'cluster_id']).count().rename(columns={'mouse_id': 'n_mice'})[['n_mice']]
    n_mice = n_mice.reset_index()
    cre_lines = processing.get_cre_lines(cluster_meta)

    figsize = (15, 4)
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for i, cre_line in enumerate(cre_lines[::-1]):
        data = n_mice[n_mice.cre_line == cre_line]
        ax[i] = sns.barplot(data=data, x='cluster_id', y='n_mice', ax=ax[i], palette='Greys')
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))

    fig.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'n_mice_per_cluster')


def plot_number_clusters_per_mouse(cluster_meta, save_dir=None, folder=None):
    n_clusters = cluster_meta.groupby(['cre_line', 'equipment_name', 'mouse_id', 'cluster_id', ]).count().reset_index().groupby(['cre_line', 'equipment_name', 'mouse_id']).count().rename(columns={'cluster_id': 'n_clusters'})[['n_clusters']]
    n_clusters = n_clusters.reset_index()
    cre_lines = processing.get_cre_lines(cluster_meta)

    # rigs = np.sort(n_clusters.equipment_name.unique())
    figsize = (20, 4)
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for i, cre_line in enumerate(cre_lines[::-1]):
        data = n_clusters[n_clusters.cre_line == cre_line]
        order = np.sort(data.mouse_id.unique())
        ax[i] = sns.barplot(data=data, x='mouse_id', y='n_clusters', order=order,
                            ax=ax[i],)  # hue='equipment_name', hue_order=rigs)
        ax[i].set_title(get_cell_type_for_cre_line(cre_line, cluster_meta))
        ax[i].set_xticklabels(order, rotation=90, fontsize=12)
        ax[i].legend(bbox_to_anchor=(1, 1), fontsize='xx-small')
    fig.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'n_clusters_per_mouse')


def plot_feature_preference_barplot(cluster_metrics, save_dir=None, folder=None):
    """
    plot fraction of clusters per cre line that prefer each feature
    """
    cre_lines = np.sort(cluster_metrics.cre_line.unique())[::-1]
    palette = utils.get_cre_line_colors()
    order = ['all-images', 'omissions', 'behavioral', 'task']

    figsize = (6, 4)
    fig, ax = plt.subplots(figsize=figsize)
    ax = sns.countplot(data=cluster_metrics, x='dominant_feature', hue='cre_line', order=order,
                       hue_order=cre_lines, palette=palette, ax=ax
                       )
    ax.legend(bbox_to_anchor=(1, 1), fontsize='xx-small', title_fontsize='xx-small')
    ax.set_xticklabels(order, rotation=45)
    ax.set_xlabel('')
    ax.set_ylabel('# clusters')
    ax.set_title('feature preference')
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'feature_preference_barplot')


def plot_exp_level_preference_barplot(cluster_metrics, save_dir=None, folder=None):
    """
    plot fraction of clusters per cre line that prefer each experience level
    """
    cre_lines = np.sort(cluster_metrics.cre_line.unique())[::-1]
    palette = utils.get_cre_line_colors()
    order = ['Familiar', 'Novel 1', 'Novel >1']

    figsize = (6, 4)
    fig, ax = plt.subplots(figsize=figsize)
    ax = sns.countplot(data=cluster_metrics, x='dominant_experience_level', hue='cre_line', order=order,
                       hue_order=cre_lines, palette=palette, ax=ax
                       )
    ax.legend(bbox_to_anchor=(1, 1), fontsize='xx-small', title_fontsize='xx-small')
    ax.set_xticklabels(order, rotation=45)
    ax.set_xlabel('')
    ax.set_ylabel('# clusters')
    ax.set_title('experience level preference')
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'exp_level_preference_barplot')


def plot_variability_reduction(cre_lines, variability_df_with_clustered_column, save_dir=None, folder=''):
    '''
    Plot the reduction in variability for clustered and unclustered data.

    Args:
    - cre_lines (list): List of CRE lines.
    - variability_df_with_clustered_column (pd.DataFrame): DataFrame containing variability data.
    This df can is the output of processing.get_sse_df_with_clustered_column
    - save_dir (str): Directory to save the plot.

    Returns:
    - None
    '''
    fig, ax = plt.subplots(1,1, figsize=(6,3))
    x1 = [0.9, 1.9, 2.9]  # not clustered x location
    x2 = [1.1, 2.1, 3.1]  # clustered x location
    xticklabels = utils.get_cell_types()
    labels = [Line2D([0],[0], marker='o', markersize=8, markerfacecolor='none', markeredgecolor='Grey', markeredgewidth=2, linewidth=0),
              Line2D([0],[0], marker='o', markersize=12, color='Grey', linewidth=0 ),
              Line2D([0],[0], marker='o', markersize=12, color='Black', linewidth=0)]

    for c, cre_line in enumerate(cre_lines):
        cre_tmp = variability_df_with_clustered_column[(variability_df_with_clustered_column.cre_line==cre_line)]
        # plot clusters means
        cluster_tmp = cre_tmp[cre_tmp.clustered==True]
        y = cluster_tmp.groupby('cluster_id').mean().values
        x = [x2[c]]*len(y)
        ax.scatter(x=x, y=y, marker='o', s=40, facecolors='none', edgecolors='Grey', linewidth=2)
        
        # plot clustered mean
        x = x2[c]
        y = cluster_tmp['sse'].mean()
        err = cluster_tmp['sse'].std()
        ax.errorbar(x=x-0.1, y=y, yerr=err, marker='o', markersize=12, color='Grey', linewidth=2)

        # plot not clustered mean
        x = x1[c]
        y = cre_tmp[(cre_tmp.clustered==False)]['sse'].mean()
        err = cre_tmp[(cre_tmp.clustered==False)]['sse'].std()
        ax.errorbar(x=x, y=y, yerr=err, marker='o', markersize=12, color='Black', linewidth=2)
        
        # add significance stars
        ax.text(x1[c]-0.01, 0.85, s='***', fontsize=12, color='Black')
        ax.plot([x1[c], x2[c]-0.1], [0.84, 0.84], color='Black', linewidth=1)
    
    ax.set_xticks([1,2,3])
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel('mean SSE values')
    ax.set_ylim([-0.1, 1])

    ax.legend(labels, ['within cluster', 'clustered data', 'unclustered data'],
              loc="center right", 
              ncol=3,
              bbox_to_anchor=[1.08, 1.15],
              borderaxespad=0, fontsize=12)
    if save_dir:
        utils.save_figure(fig, figsize=(6,3), save_dir=save_dir, folder=folder, fig_title='Reduction_in_variability')


def plot_mean_cre_variability(variability_df_with_clustered_column, save_dir=None, folder=''):
    '''
    Plot the mean variability by cell type for unclustered data.

    Args:
    - variability_df_with_clustered_column (pd.DataFrame): DataFrame containing variability data.
    This df can is the output of processing.get_sse_df_with_clustered_column
    - save_dir (str): Directory to save the plot.

    Returns:
    - None
    '''
    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    tmp = variability_df_with_clustered_column[(variability_df_with_clustered_column.clustered==False)]
    ax = sns.barplot(data=tmp, x='cre_line', y='sse', color='Grey', errwidth=2, capsize=0.1, ax=ax)
    ax.set_xticklabels(['Excitatory', 'Sst', 'Vip'], rotation=45, fontsize=16)
    ax.set_xlabel('')
    ax.set_ylim([0, 0.75])
    yticks = [0, 0.2, 0.4, 0.6]
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticks, fontsize=16)
    ax.set_ylabel('Mean variance', fontsize=16)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)

    # add significance stars
    ax.text(0.3, 0.56, s='***', fontsize=16, color='Black')
    ax.plot([0, 1], [0.55, 0.55], color='Black', linewidth=2)

    ax.text(1.3, 0.6, s='***', fontsize=16, color='Black')
    ax.plot([1, 2], [0.59, 0.59], color='Black', linewidth=2)

    ax.text(0.8, 0.72, s='n.s.', fontsize=16, color='Black')
    ax.plot([0, 2], [0.7, 0.7], color='Black', linewidth=2)

    if save_dir:
        utils.save_figure(fig, figsize=(3, 3), save_dir=save_dir, folder=folder, fig_title='Mean_variability_by_cell_type')


def plot_cluster_sizes_lineplot(grouped_df, palette=None, save_dir=None, folder=''):
    '''
    Plot the cluster sizes for each CRE line.

    Args:
    - grouped_df (pd.DataFrame): DataFrame containing clustered data.
    output of processing.normalize_cluster_size
    - palette (dict): Color palette for different CRE lines.
    - save_dir (str): Directory to save the plot.

    Returns:
    - None
    '''
    if palette is None:
        palette = utils.get_cre_line_colors()
    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    markersize = [14, 10, 10]
    linewidth = [4, 2, 2]
    ax = sns.pointplot(data=grouped_df, x='cluster_id', y='percentage',
                       hue='cre_line', palette=palette, joinlinewidth=0.1, ax=ax, markersize=markersize, linewidth=linewidth)
    ax.legend(ax.get_legend_handles_labels()[0], utils.get_cell_types(), fontsize=12)
    ax.set_ylim([0, 40])
    ax.set_xlabel('Cluster ID')
    ax.set_ylabel('% of all cells')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    if save_dir:
        utils.save_figure(fig, figsize=(3, 3), save_dir=save_dir, folder=folder, fig_title='Cluster_sizes_cre')


def plot_pie_chart_cluster_size(grouped_df, cre_lines=None, palette=None, explode_index=[0,1,1], save_dir=None, folder=''):
    '''
    Plot pie charts for cluster sizes for each CRE line.

    Args:
    - grouped_df (pd.DataFrame): DataFrame containing clustered data.
    - cre_lines (list): List of CRE lines.
    - palette (list): Color palette for different CRE lines.
    - explode_index (list): List of indices to explode pie chart slices.
    - save_dir (str): Directory to save the plot.

    Returns:
    - None
    '''
    if palette is None:
        palette = utils.get_cre_line_colors()
    if cre_lines is None:
        cre_lines = np.sort(grouped_df.cre_line.unique())
    fig, ax = plt.subplots(len(cre_lines), 1, figsize=(3, 9))
    for c, cre_line in enumerate(cre_lines[::-1]):
        cluster_ids = grouped_df[grouped_df.cre_line==cre_line]['cluster_id'].values
        cluster_id_labels = [str(cluster_id) for cluster_id in cluster_ids]
        sizes = grouped_df[grouped_df.cre_line==cre_line]['percentage'].values
        explode = [0]*len(cluster_ids)
        explode[explode_index[c]] = 0.1
        colors = [(0.7, 0.7, 0.7)]*len(cluster_ids)
        colors[explode_index[c]] = palette[::-1][c]
        pie = ax[c].pie(sizes, explode=explode, labels=cluster_id_labels, colors=colors, startangle=90)
        for w in pie[0]:
            w.set_linewidth(1)
            w.set_edgecolor('Grey')

        ax[c].axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
    if save_dir:
        utils.save_figure(fig, figsize=(3, 9), save_dir=save_dir, folder=folder, fig_title='pie_chart_cluster_size')



def plot_cluster_percent_pie_legends(save_dir=None, folder=None):
    """
    Create dummy figures with colorbars & legends for experience level modulation, feature preference, etc.
    :param save_dir:
    :param folder:
    :return:
    """
    # make figure to put everything on
    figsize = (20, 20)
    fig, ax = plt.subplots(2, 2, figsize=figsize)
    ax = ax.ravel()

    # cluster types
    cluster_types = processing.get_cluster_types()

    fake_data = pd.DataFrame()
    fake_data['cluster_id'] = np.arange(0, len(cluster_types), 1)
    fake_data['fraction'] = np.repeat(100 / len(cluster_types), len(cluster_types))
    fake_data['cluster_type'] = cluster_types
    fake_data = fake_data.merge(processing.get_cluster_type_color_df(), on='cluster_type')

    wedges, texts = ax[0].pie(fake_data.fraction.values, radius=1, wedgeprops=dict(width=0.4, edgecolor='w'),
                              colors=fake_data.cluster_type_color.values, labels=fake_data.cluster_type.values)
    ax[0].legend(bbox_to_anchor=(1.5, 1), fontsize='small')

    # experience_levels
    experience_levels = utils.get_experience_levels()
    exp_colors = utils.get_experience_level_colors()

    fake_data = pd.DataFrame()
    fake_data['cluster_id'] = np.arange(0, len(experience_levels), 1)
    fake_data['fraction'] = np.repeat(100 / len(experience_levels), len(experience_levels))
    fake_data['dominant_experience_level'] = experience_levels
    fake_data['exp_level_colors'] = exp_colors

    wedges, texts = ax[1].pie(fake_data.fraction.values, radius=1, wedgeprops=dict(width=0.4, edgecolor='w'),
                              colors=fake_data.exp_level_colors.values,
                              labels=fake_data.dominant_experience_level.values)
    ax[1].legend(bbox_to_anchor=(1.5, 1), fontsize='small')

    # experience_modulation
    experience_modulation_index_range = np.arange(-1, 1, 0.1)
    experience_modulation_index_range = np.asarray([np.round(i, 1) for i in experience_modulation_index_range])
    cmap = plt.get_cmap('RdBu')
    exp_mod_normed = ((experience_modulation_index_range + 1) / 2) * 256
    colors = [cmap(int(np.round(i)))[:3] for i in exp_mod_normed]

    fake_data = pd.DataFrame()
    fake_data['cluster_id'] = experience_modulation_index_range
    fake_data['fraction'] = np.repeat(100 / len(experience_modulation_index_range),
                                      len(experience_modulation_index_range))
    fake_data['exp_mod'] = experience_modulation_index_range
    fake_data['exp_mod_colors'] = colors

    wedges, texts = ax[2].pie(fake_data.fraction.values, radius=1, wedgeprops=dict(width=0.4, edgecolor='w'),
                              colors=fake_data.exp_mod_colors.values, labels=fake_data.exp_mod.values)
    ax[2].legend(bbox_to_anchor=(1.5, 1), fontsize='small')

    experience_modulation_index_range = np.arange(-1, 1, 0.1)
    # make fake image data with our desired range
    n = len(experience_modulation_index_range)
    m = np.zeros((n, n))
    for i in range(n):
        m[i, :] = experience_modulation_index_range
    # plot it with a colorbar
    im = ax[3].imshow(m, cmap='RdBu', vmin=-1, vmax=1)
    fig.colorbar(im, label='experience modulation', shrink=0.7)

    fig.subplots_adjust(hspace=0.9, wspace=0.9)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cluster_proportions_legends')


def plot_cluster_proportions_barplots(location_fractions, color_column='cluster_type_color', sort_by='cluster_type',
                                      save_dir=None, folder=None):
    """
    Plot fraction of cells per cluster in each area and depth, colorized by color_column input
    color_column can be ['cluster_type_color', 'exp_level_color',  'exp_mod_color']
    clusters in the barplot can be sorted by ['cluster_id', 'cluster_type', 'experience_modulation']
    Plots for all cre lines & locations
    :param location_fractions:
    :param color_column:
    :param save_dir:
    :param folder:
    :return:
    """
    locations = np.sort(location_fractions.location.unique())
    cre_lines = get_cre_lines(location_fractions)

    figsize = (15, 4)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
    for i, cre_line in enumerate(cre_lines):
        for x_pos, location in enumerate(locations):
            data = location_fractions[(location_fractions.cre_line == cre_line) & (location_fractions.location == location)]
            data = data.sort_values(by=sort_by, ascending=False)
            cluster_ids = data.cluster_id.values
            next_bar_start = 0
            for c, cluster_id in enumerate(cluster_ids):
                if c == 0:
                    this_value = data[data.cluster_id == cluster_id].fraction.values[0]
                    color = data[data.cluster_id == cluster_id][color_column].values[0]
                    ax[i].bar(x_pos, this_value, bottom=next_bar_start, color=color, edgecolor='w')
                else:
                    this_value = data[data.cluster_id == cluster_id].fraction.values[0]
                    color = data[data.cluster_id == cluster_id][color_column].values[0]
                    ax[i].bar(x_pos, this_value, bottom=next_bar_start, color=color, edgecolor='w')
                next_bar_start = next_bar_start + this_value
        ax[i].set_xticks(np.arange(len(locations)))
        ax[i].set_xticklabels(
            [get_abbreviated_location(location, abbrev_layer=False) for location in locations], rotation=90)
        ax[i].set_title(processing.get_cell_type_for_cre_line(cre_line))
        ax[i].spines['right'].set_visible(False)
        ax[i].spines['top'].set_visible(False)
        ax[i].spines['left'].set_visible(False)
        ax[i].spines['bottom'].set_visible(False)
        ax[i].invert_yaxis()
    ax[0].set_ylabel('proportion of cells')

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cluster_proportions_barplot_' + color_column)


def plot_cluster_proportions_horizontal_barplots(location_fractions, color_column='cluster_type_color', sort_by='cluster_type',
                                                 save_dir=None, folder=None):
    """
    Plot fraction of cells per cluster in each area and depth, colorized by color_column input
    color_column can be ['cluster_type_color', 'exp_level_color',  'exp_mod_color']
    clusters in the barplot can be sorted by ['cluster_id', 'cluster_type', 'experience_modulation']
    Plots for all cre lines & locations
    :param location_fractions:
    :param color_column:
    :param save_dir:
    :param folder:
    :return:
    """
    locations = np.sort(location_fractions.location.unique())
    cre_lines = get_cre_lines(location_fractions)

    figsize = (15, 4)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharex=False, sharey=False)
    for i, cre_line in enumerate(cre_lines):
        for x_pos, location in enumerate(locations):
            data = location_fractions[
                (location_fractions.cre_line == cre_line) & (location_fractions.location == location)]
            data = data.sort_values(by=sort_by, ascending=False)
            cluster_ids = data.cluster_id.values
            next_bar_start = 0
            for c, cluster_id in enumerate(cluster_ids):
                if c == 0:
                    this_value = data[data.cluster_id == cluster_id].fraction.values[0]
                    color = data[data.cluster_id == cluster_id][color_column].values[0]
                    ax[i].barh(y=x_pos, width=this_value, left=next_bar_start, color=color, edgecolor='w', height=0.6)
                    ax[i].text(s=str(cluster_id), x=next_bar_start, y=x_pos, color='gray', fontsize=12)
                else:
                    this_value = data[data.cluster_id == cluster_id].fraction.values[0]
                    color = data[data.cluster_id == cluster_id][color_column].values[0]
                    ax[i].barh(y=x_pos, width=this_value, left=next_bar_start, color=color, edgecolor='w', height=0.6)
                    ax[i].text(s=str(cluster_id), x=next_bar_start, y=x_pos, color='gray', fontsize=12)
                next_bar_start = next_bar_start + this_value
        ax[i].set_yticks(np.arange(len(locations)))
        ax[i].set_yticklabels(
            [get_abbreviated_location(location, abbrev_layer=False) for location in locations], rotation=0)
        ax[i].set_title(get_cell_type_for_cre_line(cre_line))
        ax[i].spines['right'].set_visible(False)
        ax[i].spines['top'].set_visible(False)
        ax[i].spines['left'].set_visible(False)
        ax[i].spines['bottom'].set_visible(False)
        ax[i].set_xlabel('proportion of cells')
        # ax[i].invert_yaxis()
    fig.subplots_adjust(wspace=0.6)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'cluster_proportions_horiz_barplot_' + color_column)


def plot_cluster_proportions_treemaps(location_fractions, cluster_meta, color_column='cluster_type_color',
                                      sort_by='cluster_type', save_dir=None, folder=None):
    """
    Plot fraction of cells per area and depth for each cre line as a treemap (i.e. squareified pie chart),
    colorized by color_column which can be ['cluster_type_color', 'exp_level_color',  'exp_mod_color']
    clusters in the plot can be sorted by ['cluster_id', 'cluster_type', 'experience_modulation']
    Plots for all cre lines & locations
    :param location_fractions:
    :param cluster_meta:
    :param color_column:
    :param sort_by:
    :param save_dir:
    :param folder:
    :return:
    """
    import squarify

    # hard code location order so they go in proper anatomical order in a grid
    locations = ['VISp_upper', 'VISl_upper', 'VISp_lower', 'VISl_upper']
    cre_lines = get_cre_lines(location_fractions)

    for c, cre_line in enumerate(cre_lines):
        figsize = (8, 8)
        fig, ax = plt.subplots(2, 2, figsize=figsize)
        ax = ax.ravel()
        for i, location in enumerate(locations):
            data = location_fractions[
                (location_fractions.cre_line == cre_line) & (location_fractions.location == location)]
            data = data.sort_values(by=sort_by, ascending=False)
            ax[i] = squarify.plot(sizes=data['fraction'], label=data['cluster_id'], color=data[color_column], ax=ax[i],
                                  bar_kwargs={'edgecolor': 'w'})
            ax[i].axis('off')
            ax[i].set_title(get_abbreviated_location(location, abbrev_layer=False))
        fig.suptitle(get_cell_type_for_cre_line(cre_line))

        if save_dir:
            utils.save_figure(fig, figsize, save_dir, folder, 'cluster_proportions_treemap' + cre_line[:3] + '_' + color_column)


# plot cluster sizes
def plot_cluster_size_for_cluster(cluster_size_df, cluster_id, stats_table, diff_column, ax=None):
    if ax is None:
        fig, ax = plt.subplots()

    color1 = 'gray'

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # plot size diff
    ax = sns.barplot(data=cluster_size_df[cluster_size_df['cluster_id'] == cluster_id], x='cluster_id',
                     y=diff_column, color=color1, ax=ax)
    if stats_table is not None:
        y = cluster_size_df[[diff_column, 'cluster_id']].groupby('cluster_id').mean().max()
        if stats_table[stats_table.cluster_id == cluster_id]['significant'].values[0] == True:
            color = 'DarkRed'
            pvalue = round(stats_table[stats_table.cluster_id == cluster_id]['imq'].values[0], 4)
            if pvalue < 0.001:
                marker = r'***'
                x = -0.25
            elif pvalue < 0.01:
                marker = r'**'
                x = -0.2
            elif pvalue <= 0.05:
                marker = r'*'
                x = -0.1

        else:
            x = -0.25
            marker = r'n.s.'
            color = 'Black'

        ax.text(x, y, s=marker, fontsize=24, color=color )

    ax.axhline(0, color='gray')
    ax.set_xlabel('')
    # ax.set_ylim([-0.4, 1])
    ax.set_xlim([-1, 1])
    ax.set_xticklabels('', fontsize=12)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=12)
    # ax.set_title(f'cluster {cluster_id}', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_ylabel('size vs. shuffle', color=color1, fontsize=12)
    ax.set_yticklabels(np.round(ax.get_yticks(), 1), color=color1, fontsize=12)

    ax.set_zorder(ax.get_zorder() + 1)
    ax.patch.set_visible(False)

    return ax


def plot_cluster_size(cluster_size_df, cre_line=None, shuffle_type=None, stats_table=None, diff_column='cluster_size_diff',
                      ax=None, figsize=None, save_dir=None, folder=None):
    if cre_line is not None:
        if isinstance(cre_line, str):
            cluster_size_df = cluster_size_df[cluster_size_df.cre_line == cre_line]
        if stats_table is not None:
            stats_table = stats_table[stats_table.cre_line == cre_line]

    # select which shuffle type to plot
    if shuffle_type is not None:
        cluster_size_df = cluster_size_df[cluster_size_df.shuffle_type == shuffle_type]
        if stats_table is not None:
            stats_table = stats_table[stats_table.shuffle_type == shuffle_type]
    cluster_ids = cluster_size_df.cluster_id.unique()
    if figsize is None:
        figsize = (3.5 * len(cluster_ids), 2)
    if ax is None:
        fig, ax = plt.subplots(1, len(cluster_ids), figsize=figsize, sharey='row')
        ax = ax.ravel()

    # plot cluster size first
    for i, cluster_id in enumerate(cluster_ids):
        ax[i] = plot_cluster_size_for_cluster(cluster_size_df, cluster_id, stats_table=stats_table, diff_column=diff_column, ax=ax[i])

    fig.subplots_adjust(hspace=1.2, wspace=0.6)
    plt.suptitle(processing.get_shuffle_label(shuffle_type), x=0.52, y=1.15)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder,
                          f'{shuffle_type}_size_barplot' + cre_line[:3]  )

    return ax


def plot_cluster_size_for_cluster(cluster_size_df, cluster_id, 
                                                  y = 'abs_cluster_size_diff', y_lims= None, ax=None):

    if ax is None:
        fig, ax = plt.subplots()

    color = 'gray' # color for shuffle size difference
   
    # plot size diff
    ax = sns.barplot(data=cluster_size_df[cluster_size_df['cluster_id'] == cluster_id], x='cluster_id',
                      y=y, color=color, ax=ax)
    ax.axhline(0, color='gray')
    ax.set_xlabel('')
    if y_lims is None:
        y_lims=[-50, 50] #arbitrary number will not work
    ax.set_ylim(y_lims)
    ax.set_xlim([-1, 1])
    ax.set_xticks([1, 0])
    ax.set_xticklabels('', fontsize=12)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=12)
    ax.set_title(f'cluster {cluster_id}', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.set_ylabel('size vs. shuffle', color=color, fontsize=12)
    ax.set_yticklabels(np.round(ax.get_yticks(), 1), color=color, fontsize=12)

    ax.set_zorder(ax.get_zorder() + 1)
    ax.patch.set_visible(False)

    return ax

def plot_cluster_size_difference(cluster_size_df, cre_line=None, shuffle_type=None,
                                      ax=None, figsize=None, save_dir=None, folder=None):
    '''
    Function to plot cluster size and probability of cluster for each cluster id.

    :param cluster_size_df: dataframe with cluster size for each cluster
    :param shuffle_probability_df: dataframe with probability of cluster for each cluster
    :param cre_line: cre line to plot
    :param shuffle_type: shuffle type to plot
    :param ax: axes to plot on
    :param figsize: figure size
    :param save_dir: directory to save figure
    :param folder: folder to save figure
    :return:
        ax: axes with plot'''
    cluster_ids = cluster_size_df.cluster_id.unique()
    if cre_line is not None:
        if isinstance(cre_line, str):
            cluster_size_df = cluster_size_df[cluster_size_df.cre_line == cre_line]
            shuffle_probability_df = shuffle_probability_df[shuffle_probability_df.cre_line == cre_line]

    # select which shuffle type to plot
    if shuffle_type is not None:
        cluster_size_df = cluster_size_df[cluster_size_df.shuffle_type == shuffle_type]
        shuffle_probability_df = shuffle_probability_df[shuffle_probability_df.shuffle_type == shuffle_type]
    
    if figsize is None:
        figsize = (3.5 * len(cluster_ids), 2)
        if ax is None:
            fig, ax = plt.subplots(1, len(cluster_ids), figsize=figsize, sharey='row')
            ax = ax.ravel()
    if ax is None:
        fig, ax = plt.subplots(1, len(cluster_ids), figsize=figsize, sharey='row')
        ax = ax.ravel()

    # set variables
        # y axis to plot
    y = 'probability'

    # y axis limits
    # for some reason sharey does not work with cluster size on this plot, so here I am trying to standardize y axis to cre across cluster ids
    y2_min = cluster_size_df.groupby('cluster_id').min()[y].min()
    y2_max = cluster_size_df.groupby('cluster_id').max()[y].max()
    y2_lims = [y2_min, y2_max]
    

    # plot cluster size first
    for i, cluster_id in enumerate(cluster_ids):
        ax[cluster_id-1] = plot_cluster_size_for_cluster(cluster_size_df, cluster_id, y=y, ax=ax[cluster_id-1])

    fig.subplots_adjust(hspace=1.2, wspace=0.6)
    plt.suptitle(cre_line, x=0.52, y=1.15)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder,
                          fig_title = f'{shuffle_type}_prob_size' + cre_line[:3], formats = ['.png', '.pdf'])

    return ax


def plot_cluster_size_difference_for_shuffle(cluster_size_diff, y='cluster_size_diff', sharey=True, save_dir=None, folder='',):
    '''
    Load saved data file containing a dictionary with key for threshold, then within that key,
    values are difference in cluster size between original and shuffled clusters for every iteration of the shuffle

    threshold: threshold on SSE to use to determine whether shuffled clusters matches original clusters
    save_dir: folder where pickle file containing shuffled data results is stored
    pkl_filename: name of the file containing shuffled data results

    Example data can be found here:
    tmp_save_dir = r'\\allen\programs\braintv\workgroups\nc-ophys\visual_behavior\platform_paper_plots\figure_4\all_cre_clustering_082823_n_14\240101_SSE_general'
    pkl_filename = 'Cluster_size_difference_for_Marina.pkl'
    threshold = 0.1
    '''
    # load dict and turn into dataframe

    # make the plot
    figsize = (14, 3)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=sharey)
    for i, cre_line in enumerate(np.sort(cluster_size_diff.cre_line.unique())):
        data=cluster_size_diff[cluster_size_diff.cre_line == cre_line]
        ax[i] = sns.barplot(data=data, x='cluster_id', y=y, color='gray', width=0.7, ax=ax[i])
        ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line))
        ax[i].set_xlabel('Cluster ID')
        ax[i].set_ylabel('')
        # ax[i].set_ylim(data[y].min(), data[y].max())
        ylabel = 'Difference in cluster size\n(normalized to population size)'
        if y == 'abs_cluster_size_diff':
            ylabel = 'Difference in cluster size\n(original - shuffle)'
        if y == 'cluster_size_diff':
            ylabel = 'Difference in cluster size\n(original - shuffle / original + shuffle)'

    ax[0].set_ylabel(ylabel)
    plt.subplots_adjust(hspace=0.2, wspace=0.1)

    # save it
    if save_dir:
        filename = 'difference_in_cluster_size_shuffle_control ' + y
        utils.save_figure(fig, figsize, save_dir, folder, filename)


def plot_cluster_probability_for_shuffle(probability, save_dir=None, folder='', cre_lines=None):
    '''
    Load saved data file containing a dictionary with key for threshold, then within that key,
    values are difference in cluster size between original and shuffled clusters for every iteration of the shuffle

    threshold: threshold on SSE to use to determine whether shuffled clusters matches original clusters
    save_dir: folder where pickle file containing shuffled data results is stored
    pkl_filename: name of the file containing shuffled data results

    Example data can be found here:
    tmp_save_dir = r'\\allen\programs\braintv\workgroups\nc-ophys\visual_behavior\platform_paper_plots\figure_4\all_cre_clustering_082823_n_14\240101_SSE_general'
    pkl_filename = 'Probability_for_Marina.pkl'
    threshold = 0.1
    '''

    # make the plot
    if cre_lines is None:
        figsize = (5, 3)
        fig, ax = plt.subplots(figsize=figsize)
        ax = sns.barplot(data=probability,
                            x='cluster_id', y='probability', color='gray', width=0.7, ax=ax)
        ax.set_title('All cells')
        ax.set_xlabel('Cluster ID')
        ax.set_ylabel('')
        ax.set_ylim(-0.1, 1.1)
        ax.set_ylabel('Probability of cluster\nappearing in shuffle')

    else:
        figsize = (12, 3)
        fig, ax = plt.subplots(1, 3, figsize=figsize, sharex=True, sharey=True)
        for i, cre_line in enumerate(np.sort(probability.cre_line.unique())):
            ax[i] = sns.barplot(data=probability[probability.cre_line == cre_line],
                                x='cluster_id', y='probability', color='gray', width=0.7, ax=ax[i])
            ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line))
            ax[i].set_xlabel('Cluster ID')
            ax[i].set_ylabel('')
            ax[i].set_ylim(-0.1, 1.1)
        ax[0].set_ylabel('Probability of cluster\nappearing in shuffle')
        plt.subplots_adjust(hspace=0.2, wspace=0.1)
        suffix = '_cre'

    # save it
    if save_dir:
        filename = 'cluster_probability_shuffle_control'
        utils.save_figure(fig, figsize, save_dir, folder, filename)


def plot_cluster_size_and_probability_for_cluster(cluster_size_df, shuffle_probability_df, cluster_id, 
                                                  y1 = 'probability', y2 = 'abs_cluster_size_diff', y1_lims= None, y2_lims=None, ax=None):

    if ax is None:
        fig, ax = plt.subplots()

    color1 = 'gray' # color for shuffle size difference
    color2 = 'steelblue' # color for probability scale
    # plot probability first

    ax = sns.pointplot(data=shuffle_probability_df[shuffle_probability_df['cluster_id'] == cluster_id],
                       x='cluster_id', y=y1, ax=ax, color=color2, linestyles='', markers='o', scale=1.5)
    ax.set_xlabel('')
    ax.set_xticks([0.5, 0])
    ax.set_xlim([-1, 1])
    ax.set_xticklabels('')

    if y1_lims is None:
        y1_lims=[-0.1, 1.1] #arbitrary number that works
    ax.set_ylim(y1_lims)
    
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)

   # ax.set_yticklabels(np.round(ax.get_yticks(), 1), color=color2, fontsize=12)
    if cluster_id == 1:
        ax.set_ylabel('probability', color=color2, fontsize=16)
        ax.set_yticklabels(np.round(ax.get_yticks(), 1), color=color2, fontsize=16)
    else:
        ax.set_ylabel('')
        ax.set_yticklabels('')

    # plot size diff
    ax2 = ax.twinx()
    ax2 = sns.barplot(data=cluster_size_df[cluster_size_df['cluster_id'] == cluster_id], x='cluster_id',
                      y=y2, color=color1, ax=ax2)
    ax2.axhline(0, color='gray')
    ax2.set_xlabel('')
    if y2_lims is None:
        y2_lims=[-50, 50] #arbitrary number will not work
    ax2.set_ylim(y2_lims)
    ax2.set_xlim([-1, 1])
    ax2.set_xticks([1, 0])
    ax2.set_xticklabels('')
    ax2.set_title(f'cluster {cluster_id}', fontsize=16)
    ax2.spines['top'].set_visible(False)
    ax2.spines['bottom'].set_visible(False)
    # ax.spines['left'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    if cluster_id == 12:
        ax2.set_ylabel('size difference', color=color1, fontsize=16)
        ax2.set_yticklabels(np.round(ax2.get_yticks(), 1), color=color1, fontsize=16)
    else:
        ax2.set_ylabel('')
        ax2.set_yticklabels('')

    #ax.set_zorder(ax.get_zorder() + 1)
    #ax.patch.set_visible(False)

    return ax


def plot_cluster_size_and_probability(cluster_size_df, shuffle_probability_df, cre_line=None, shuffle_type=None,
                                      ax=None, figsize=None, save_dir=None, folder=None):
    '''
    Function to plot cluster size and probability of cluster for each cluster id.

    :param cluster_size_df: dataframe with cluster size for each cluster
    :param shuffle_probability_df: dataframe with probability of cluster for each cluster
    :param cre_line: cre line to plot
    :param shuffle_type: shuffle type to plot
    :param ax: axes to plot on
    :param figsize: figure size
    :param save_dir: directory to save figure
    :param folder: folder to save figure
    :return:
        ax: axes with plot'''
    cluster_ids = cluster_size_df.cluster_id.unique()
    if cre_line is not None:
        if isinstance(cre_line, str):
            cluster_size_df = cluster_size_df[cluster_size_df.cre_line == cre_line]
            shuffle_probability_df = shuffle_probability_df[shuffle_probability_df.cre_line == cre_line]

    # select which shuffle type to plot
    if shuffle_type is not None:
        cluster_size_df = cluster_size_df[cluster_size_df.shuffle_type == shuffle_type]
        shuffle_probability_df = shuffle_probability_df[shuffle_probability_df.shuffle_type == shuffle_type]
    
    if figsize is None:
        figsize = (2.5 * len(cluster_ids), 3)
        if ax is None:
            fig, ax = plt.subplots(1, len(cluster_ids), figsize=figsize, sharey='row')
            ax = ax.ravel()
    if ax is None:
        fig, ax = plt.subplots(1, len(cluster_ids), figsize=figsize, sharey='row')
        ax = ax.ravel()

    # set variables
        # y axis to plot
    y1 = 'probability'
    y2 = 'abs_cluster_size_diff' # can be normalized difference

    # y axis limits
    # for some reason sharey does not work with cluster size on this plot, so here I am trying to standardize y axis to cre across cluster ids
    cluster_size_df[y2] = cluster_size_df[y2].replace(np.nan, 0)
    y2_min = cluster_size_df.groupby('cluster_id').mean()[y2].min()
    y2_max = cluster_size_df.groupby('cluster_id').mean()[y2].max()
    y2_lims = [y2_min, y2_max]
    

    # plot cluster size first
    for i, cluster_id in enumerate(cluster_ids):
        ax[i] = plot_cluster_size_and_probability_for_cluster(cluster_size_df, shuffle_probability_df, cluster_id, y1=y1, y2=y2, y2_lims=y2_lims, ax=ax[cluster_id-1])
    fig.subplots_adjust(hspace=1.2, wspace=0.6)
    plt.suptitle(cre_line, x=0.52, y=1.15)
    plt.tight_layout()
    if save_dir:
        utils.save_figure(fig, figsize, save_dir=save_dir, folder=folder,
                          fig_title = f'{shuffle_type}_prob_size' + cre_line[:3], formats = ['.png', '.pdf'])

    return ax


def plot_matched_clusters_heatmap(SSE_mapping, mean_dropout_scores_unstacked, metric='mean', shuffle_type=None,
                                  cre_line=None, abbreviate_features=True, abbreviate_experience=True, small_fontsize=False,
                                  cbar=False, save_dir=None, folder=None, figsize=None):
    ''' This function can plot mean (or other metric like std, median, or custom function) of matched shuffle clusters. This is helpful to see
    how well matching worked but it does not show clusters that were not matched with any original clusters.
    INPUT:
    SSE_mapping: dictionary for each n_boot, original cluster_id: matched shuffled cluster_id
    mean_dropout_scores_unstacked: dictionary ofmean unstacked dropout scores  cluster_id: unstached pd.Data'''


    all_clusters_means_dict = processing.get_matched_clusters_means_dict(SSE_mapping,
                                                                         mean_dropout_scores_unstacked,
                                                                         metric=metric, shuffle_type=shuffle_type,
                                                                         cre_line=cre_line)
    cluster_ids = all_clusters_means_dict.keys()
    if figsize is None:
        figsize = (3.5 * len(cluster_ids), 2)

    fig, ax = plt.subplots(1, len(cluster_ids), figsize=figsize, sharex='row', sharey='row')
    ax = ax.ravel()

    for i, cluster_id in enumerate(cluster_ids):
        if all_clusters_means_dict[cluster_id].sum().sum() == 0:
            hm_color = 'Greys'
        else:
            hm_color = 'Blues'
        features = processing.get_features_for_clustering()
        mean_dropout_df = all_clusters_means_dict[cluster_id].loc[features]  # order regressors in a specific order
        ax[i] = sns.heatmap(mean_dropout_df, cmap=hm_color, vmin=0, vmax=1,
                            ax=ax[i], cbar=cbar, cbar_kws={'label': 'coding score'})

        if abbreviate_features:
            # set yticks to abbreviated feature labels
            feature_abbreviations = get_abbreviated_features(mean_dropout_df.index.values)
            ax[i].set_yticklabels(feature_abbreviations, rotation=0)
        else:
            ax[i].set_yticklabels(mean_dropout_df.index.values, rotation=0, fontsize=14)
        if abbreviate_experience:
            # set xticks to abbreviated experience level labels
            exp_level_abbreviations = get_abbreviated_experience_levels(mean_dropout_df.columns.values)
            ax[i].set_xticklabels(exp_level_abbreviations, rotation=90)
        else:
            ax[i].set_xticklabels(mean_dropout_df.columns.values, rotation=90, fontsize=14)
        ax[i].set_ylim(0, mean_dropout_df.shape[0])
        # invert y axis so images is always on top
        ax[i].invert_yaxis()
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        ax[i].set_title(f'cluster {cluster_id}')
        if small_fontsize:
            ax[i] = standardize_axes_fontsize(ax[i])

    # shuffle_type_dict = {'experience': 'cell id shuffle',
    #                     'experience_within_cell': 'exp label shuffle'}

    # plt.suptitle(cre_line + ' ' + shuffle_type_dict[shuffle_type])
    fig.subplots_adjust(hspace=1.2, wspace=0.6)
    # plt.tight_layout()
    if cre_line is None:
        cre_line_suffix = 'all'
    else:
        cre_line_suffix = cre_line[:3]

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder,
                          f'{metric}_{shuffle_type}dropout_matched_clusters' + cre_line_suffix, formats = ['.png'])


def plot_matched_clusters_heatmap_remapped(all_clusters_means_dict, abbreviate_features=True, abbreviate_experience=True, small_fontsize=False,
                                  session_colors=True, plot_as_rows=False, save_dir=None, folder=None, figsize=None, ax=None):
    ''' This function needs work to be able to plot the heatmap with the remapped colors. It is not working yet.'''

    cluster_ids = all_clusters_means_dict.keys()
    if figsize is None:
        figsize = (2.5 * len(cluster_ids), 1.8)

    if 'all-images' in all_clusters_means_dict[1].index.values:
        features = processing.get_features_for_clustering()
    else:
        features = processing.get_feature_labels_for_clustering()

    if ax is None:
        format = True
        if plot_as_rows:
            figsize = (3, 2 * len(cluster_ids))
            fig, ax = plt.subplots(len(cluster_ids), 1, figsize=figsize, sharex=True, sharey=True)
            ax = ax.ravel()
        else:
            figsize = (2 * len(cluster_ids), 1.5)
            fig, ax = plt.subplots(1, len(cluster_ids), figsize=figsize, sharex=True, sharey=True)
            ax = ax.ravel()
    else:
        format = False

    # fontsize = 16

    for i, cluster_id in enumerate(cluster_ids):
        
        mean_dropout_df = all_clusters_means_dict[cluster_id].loc[features]  # order regressors in a specific order
        
        if session_colors:
            flattened_mean = pd.DataFrame(mean_dropout_df.stack()).T
            flattened_mean_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(flattened_mean)
            flattened_mean_remapped = flattened_mean_remapped.T.unstack().copy()
        else:
            flattened_mean_remapped = mean_dropout_df.copy()
            coding_score_cmap = 'Greys'
            vmax = 1
        
        ax[i] = sns.heatmap(flattened_mean_remapped, cmap=coding_score_cmap, vmin=0, vmax=vmax,
                            ax=ax[i], cbar=False) # cbar_kws={'label': 'coding score'}
        
    
        if abbreviate_features:
            # set yticks to abbreviated feature labels
            feature_abbreviations = get_abbreviated_features(mean_dropout_df.index.values)
            ax[i].set_yticklabels(feature_abbreviations, rotation=0)
        else:
            ax[i].set_yticklabels(mean_dropout_df.index.values, rotation=0,) #fontsize=14)
        if abbreviate_experience:
            # set xticks to abbreviated experience level labels
            exp_level_abbreviations = get_abbreviated_experience_levels(mean_dropout_df.columns.values)
            ax[i].set_xticklabels(exp_level_abbreviations, rotation=0, )# fontsize=14)
            utils.color_xaxis_labels_by_experience(ax[i])
        else:
            ax[i].set_xticklabels(mean_dropout_df.columns.values, rotation=90, )#fontsize=14)
        ax[i].set_ylim(0, mean_dropout_df.shape[0])
        # invert y axis so images is always on top
        ax[i].invert_yaxis()
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        ax[i].set_title(f'cluster {cluster_id}')
        if small_fontsize:
            ax[i] = standardize_axes_fontsize(ax[i])

        ax[i].set_title('Cluster ' + str(cluster_id), )#fontsize=16)

        sns.despine(ax=ax[i], top=False, bottom=False, right=False, left=False)
        ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False)

    plt.subplots_adjust(hspace=0.4, wspace=0.25)
    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, 'mean_dropout_matched_clusters')


def plot_unraveled_clusters_mean(cre_line, cre_line_dfs, save_dir=None, folder='', tag='', ax=None, figsize=(12,2)):
    """
    Plot the mean of the feature matrix for a given cre_line.

    Args:
    - cre_line (str): The cre_line for which to plot the mean feature matrix.
    - cre_line_dfs (dict): A dictionary where keys are cre_lines and values are feature matrices.
    - save_dir (str): The directory to save the plot.

    Returns:
    - None
    """

    feature_matrix = cre_line_dfs[cre_line]
    data_means = feature_matrix.mean().unstack().loc[['all-images', 'omissions', 'behavioral', 'task']].stack().values
    data_means = np.reshape(data_means, (1,12))
    fig, ax = plt.subplots(1,1,figsize = (12, 2))
    ax = sns.heatmap(data_means, cmap='Blues', vmax=.5, ax=ax)
    ax.set_xticklabels('')
    ax.set_yticklabels(['mean'], fontsize=16)
    plt.tight_layout()
    if save_dir is not None:
        utils.save_figure(fig, figsize=(12,2), save_dir=save_dir, folder='', 
                      fig_title=f'{cre_line}_mean_unraveled_dropout_scores')
    

def plot_unraveled_clusters(feature_matrix, cluster_meta, sort_order=None, cre_line=None, save_dir=None, folder='', tag='',
                            ax=None, figsize=(4, 7), rename_columns=False):
    '''function to plot unraveled clusters (not means).
    INPUT:
    feature_matrix: (pd.DataFrame) dataframe of dropout scores with cell_specimen_id as index
    cluster_meta: (pd.DataFrame) dataframe with cre_line, cell_specimen_id and cluster_id as columns
    sort_order: either dictionary with cre_line as keys (then provide cre_line) or list/np.array of sorted clusters
                default is None, then uses get_sorted_cluster_ids function to get clusters in descending size order
                from cluster_meta
    cre_line: (str) if cluster_meta and sort_order contain all cre_lines, you can select which one to plot, default=None
    save_dir: (str) if you wish to save figure, default=None
    save_dir: (str) if you wish to save figure, you can add a folder to the path, default=''
    tag: (str) when saving figure, this is a unique tag that will be added to figure name, default=''
    ax: (obj) if you want to provide axis to plot on, default=None
    figsize: (tuple), if you want to change figsize, default=(4,7)
    rename_columns: (boolean), change experience level columns from Novel 1 and Novel >1 to Novel and Novel+,
                default=False


    Returns:
        '''
    if ax is None:
        figsize = figsize
        fig, ax = plt.subplots(1, 1, figsize=figsize)

    if sort_order is None:
        sort_order = processing.get_sorted_cluster_ids(cluster_meta)

    if cre_line is not None:
        sort_order = sort_order[cre_line]
        cluster_meta = cluster_meta[cluster_meta.cre_line == cre_line]

    # re name clusters after sorting by cluster size
    sorted_cluster_ids = {}
    for i, j in enumerate(sort_order):
        sorted_cluster_ids[j] = i + 1

    cluster_meta = cluster_meta.replace({'cluster_id': sorted_cluster_ids})

    if 'cell_specimen_id' in cluster_meta.columns:
        cluster_meta = cluster_meta.set_index('cell_specimen_id')

    if rename_columns is True:
        feature_matrix = feature_matrix.rename(columns={'Novel 1': 'Novel', 'Novel >1': 'Novel+'}, level=1)

    cell_order = cluster_meta.sort_values(by=['cluster_id']).index.values
    label_values = cluster_meta.sort_values(by=['cluster_id']).cluster_id.values

    data = feature_matrix.loc[cell_order]
    ax = sns.heatmap(data.values, cmap='Blues', ax=ax, vmin=0, vmax=1,
                     robust=True, cbar_kws={"drawedges": False, "shrink": 0.7, "label": 'coding score'})

    cell_type = get_cell_type_for_cre_line(cre_line)
    ax.set_title(cell_type)
    ax.set_ylabel('cells')
    ax.set_ylim(0, data.shape[0])
    ax.set_yticks([0, data.shape[0]])
    ax.set_yticklabels((0, data.shape[0]), fontsize=14)
    ax.set_ylim(ax.get_ylim()[::-1])  # flip y axes so larger clusters are on top
    ax.set_xlabel('')
    ax.set_xlim(0, data.shape[1])
    ax.set_xticks(np.arange(0, data.shape[1]) + 0.5)
    ax.set_xticklabels([key[1] + ' -  ' + key[0] for key in list(data.keys())], rotation=90, fontsize=14)

    cluster_divisions = np.where(np.diff(label_values) == 1)[0]
    for y in cluster_divisions:
        ax.hlines(y, xmin=0, xmax=feature_matrix.shape[1], color='k')

    fig.subplots_adjust(wspace=0.5)
    if save_dir is not None:
        utils.save_figure(fig, figsize, save_dir, folder, f'feature_matrix_sorted_by_cluster_id_{tag}')


### basic coding score features ###


def get_fraction_cells_for_column(coding_score_metrics, column_to_group = 'dominant_feature'):
    n_cells = coding_score_metrics.reset_index().groupby(['cre_line', column_to_group]).count()[['cell_specimen_id']].rename(columns={'cell_specimen_id': 'n_cells'})
    total_cells = coding_score_metrics.reset_index().groupby(['cre_line']).count()[['cell_specimen_id']].rename(columns={'cell_specimen_id': 'total_cells'})
    fraction_cells = n_cells.reset_index().merge(total_cells, on='cre_line', how='left')
    fraction_cells['fraction'] = fraction_cells.n_cells/fraction_cells.total_cells
    return fraction_cells


def plot_fraction_cells_distribution_stacked_barplot(coding_score_metrics, metric, palette=None, title='', hue_order=None, legend=False, ax=None):
    '''
    plot stacked barplot of fraction cells belonging to each category in metric column
    coding_score_metrics must be dataframe with cells as rows with various metadata columns
    metric must be a column in coding_score_metrics that contains a categorical variable to group cells by
    '''
    fraction_cells = get_fraction_cells_for_column(coding_score_metrics, column_to_group=metric)
    if hue_order is None:
        hue_order = np.sort(fraction_cells[metric].unique())
    if palette is None:
        palette = sns.color_palette()
    if ax is None:
        figsize = (3,2.5)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.histplot(fraction_cells, y='cre_line', hue=metric, hue_order=hue_order, weights='fraction',
                multiple='stack', palette=palette, shrink=0.8, alpha=0.7)
    ax.set_yticklabels([utils.get_abbreviated_cell_type(cre_line) for cre_line in utils.get_cre_lines()])
    ax.set_ylabel('')
    ax.set_xlabel('Fraction of cells')
    ax.set_title(title)
    # ax.legend(hue_order, bbox_to_anchor=(1,1),  title='', fontsize='x-small')
    if legend == False:
        ax.get_legend().remove()



## Plotting functions for response metrics of the clusters ###

def plot_distribution(data_array1, data_array2, exp_level_1, exp_level_2, 
                      ax = None, bins=30, density=True, label=False, test='MW', suffix='', cre='all', rm_f=''):
    ''' function to plot two separate distribution of response metrics 
    test can be MW for two sample comparison or W for within one sample comparison
    
    INPUT:
    
        data_array1: (np.array) array of response metrics for one cluster group
        data_array2: (np.array) array of response metrics for another cluster group
        exp_level_1: (str) experience level of first cluster group
        exp_level_2: (str) experience level of second cluster group
        ax: (obj) axis to plot on, default=None
        bins: (int) number of bins for histogram, default=30
        density: (boolean) if True, plot density instead of count, default=True
        label: (boolean) if True, add label to plot, default=False
        test: (str) test to use for significance, default='MW', other other options are 'ttest' and 'W' for within sample comparison
         suffix: (str) suffix to add to plot title, default='' '''
    
     
    if ax is None:
        fig, ax = plt.subplots(1,1)
    
    if exp_level_1 == exp_level_2:
        linecolor_1 = 'blue'
        linecolor_2 = 'black'
    else:
        linecolor_1 = None
        linecolor_2 = None 
        
    
    ax.hist(data_array1, bins=bins, density=density, alpha=0.5, color=gvt.project_colors()[exp_level_1], edgecolor=linecolor_1, label=label)
    ax.hist(data_array2, bins=bins, density=density, alpha=0.5, color=gvt.project_colors()[exp_level_2], edgecolor=linecolor_2, label=label)
    
    # add stats if both data arrays are not empty
    if len(data_array1)!=0 and len(data_array2)!=0:
        t, p = processing.add_significance(data_array1, data_array2, test=test)
        ymax = ax.get_yticks()[-1]
        xmin = ax.get_xticks()[0]
        ax.text(xmin, ymax+ymax*.2, f'{test} p-value: {p:.4f}', ha='left', va='top', bbox=dict(facecolor='white', alpha=0.5))
    
    ax.set_title(cre)
    ax.set_xlabel(rm_f+ suffix)
    plt.tight_layout()


def plot_boxplot(data_array1, data_array2, exp_level_1, exp_level_2, 
                      ax = None, patch_artist=True, widths = 0.5, test= 'MW', suffix='', cre='all', rm_f=''):
    ''' function to plot two separate distribution of response metrics 
    test can be MW for two sample comparison or W for within one sample comparison
    
    Input:
    
        data_array1: (np.array) array of response metrics for one cluster group
        data_array2: (np.array) array of response metrics for another cluster group
        exp_level_1: (str) experience level of first cluster group
        exp_level_2: (str) experience level of second cluster group
        ax: (obj) axis to plot on, default=None
        patch_artist: (boolean) if True, fill boxplot with color, default=True
        widths: (float) width of boxplot, default=0.5
        test: (str) test to use for significance, default='MW', other other options are 'ttest' and 'W' for within sample comparison
        suffix: (str) suffix to add to plot title, default='' '''
        
    from visual_behavior_glm import GLM_visualization_tools as gvt
    if ax is None:
        fig, ax = plt.subplots(1,1)
    
    
    stats=True
    if len(data_array1)==0:
        data_array1 = [np.nan, np.nan]
        stats = False
    else:
        nan_mask = np.isnan(data_array1)
        # Remove NaN values from the array
        data_array1 = data_array1[~nan_mask]
    

    if len(data_array2)==0:
        data_array2 = [np.nan, np.nan]
        stats = False
    else:
        nan_mask = np.isnan(data_array2)
        # Remove NaN values from the array
        data_array2 = data_array2[~nan_mask]
        
        
    bplot = ax.boxplot(np.squeeze([data_array1,data_array2]).T, patch_artist=patch_artist, widths=widths)
    colors = [gvt.project_colors()[exp_level_1],gvt.project_colors()[exp_level_2]]
    # change color
    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
    ax.set_yscale('log')  
    # add stats if both data arrays are not empty
    if stats is True:
        t, p = processing.add_significance(data_array1, data_array2, test=test)
        ymax = ax.get_yticks()[-1]
        xmin = ax.get_xticks()[0]
        ax.text(xmin, ymax+ymax*.2, f'{test} p-value: {p:.4f}', ha='left', va='top', bbox=dict(facecolor='white', alpha=0.5))
    if exp_level_2 == 'Novel >1':
        exp_level_2 = 'Novel+'
    if exp_level_1 == 'Novel >1':
        exp_level_1 = 'Novel+'
    ax.set_xticklabels([exp_level_1, exp_level_2])
    ax.set_title(cre)
    ax.set_xlabel(rm_f+ suffix)
    
    plt.tight_layout()


def get_feature_colors_and_labels():
    c = sns.color_palette()
    feature_colors = [c[2], c[9], c[8], c[1] ]

    feature_labels_dict = {'all-images': 'images',
                         'omissions': 'omissions',
                         'task': 'task',
                          'behavioral': 'behavior',}
    return feature_colors, feature_labels_dict


def get_feature_colors_with_gray():
    feature_colors, feature_labels_dict = get_feature_colors_and_labels()
    feature_colors = [(0.5, 0.5, 0.5)] + feature_colors
    return feature_colors



def plot_barplot_of_metric_value_for_pref_feature(metrics, x, xlabel,
                                                  save_dir=None, folder=None, ax=None):
    '''
    Plots mean and CI of metric distribution with preferred feature on y axis and metric value on x
    values averaged across cre lines

    metrics is a merged table of coding score metrics & model free metrics, computed using
     processing.generate_merged_table_of_coding_score_and_model_free_metrics()

    x is a column in metrics table
    xlabel is the string used for plotting
    '''
    feature_colors, feature_labels_dict = get_feature_colors_and_labels()
    features = list(feature_labels_dict.keys())
    feature_labels = list(feature_labels_dict.values())

    # limit metrics to the preferred experience level for each cell so each cell only counts once
    data = metrics[metrics.pref_experience_level == True].copy()
    # data = metrics.copy()

    if ax is None:
        figsize = (3, 2.5)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.barplot(data=data, y='dominant_feature_cluster', x=x,
                     orient='h', order=features, palette=feature_colors, width=0.8, alpha=0.7, ax=ax, )
    # ax.legend(fontsize='x-small', bbox_to_anchor=(1, 1))
    if xlabel is None:
        xlabel = x
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Max feature')
    ax.set_yticklabels(feature_labels, rotation=0);

    if save_dir:
        filename = 'metric_dist_for_pref_feature_barplot_' + x
        utils.save_figure(fig, figsize, os.path.join(save_dir, folder), 'metric_distributions', filename)
    return ax


def plot_boxplot_of_metric_value_for_pref_feature_by_cre(metrics, x, xlabel=None,
                                                         save_dir=None, folder=None, ax=None):
    '''
    Plots mean and CI of metric distribution with cre lines on y axis, metric value on x,
    and preferred feature indicated via hues

    metrics is a merged table of coding score metrics & model free metrics, computed using
     processing.generate_merged_table_of_coding_score_and_model_free_metrics()

    x is a column in metrics table
    xlabel is the string used for plotting
    '''
    feature_colors, feature_labels_dict = get_feature_colors_and_labels()
    features = list(feature_labels_dict.keys())
    feature_labels = list(feature_labels_dict.values())
    cre_lines = utils.get_cre_lines()
    cell_type_labels = [utils.get_abbreviated_cell_type(cre_line) for cre_line in cre_lines]

    # limit metrics to the preferred experience level for each cell so each cell only counts once
    data = metrics[metrics.pref_experience_level == True]

    if ax is None:
        figsize = (4, 2.5)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.boxplot(data=data, y='cre_line', x=x, showfliers=False,
                     orient='h', order=cre_lines, width=0.8, ax=ax, boxprops=dict(alpha=.7),
                     hue='dominant_feature_cluster', hue_order=features, palette=feature_colors)
    ax.legend(fontsize='x-small', bbox_to_anchor=(1, 1))
    if xlabel is None:
        xlabel = x
    ax.set_xlabel(xlabel)
    ax.set_ylabel('')
    ax.set_yticklabels(cell_type_labels, rotation=0);

    if save_dir:
        filename = 'metric_dist_for_pref_feature_boxplot_split_by_cre_' + x
        utils.save_figure(fig, figsize, os.path.join(save_dir, folder), 'metric_distributions', filename)
    return ax


def plot_barplot_of_metric_value_for_pref_exp_level(metrics, x, xlabel,
                                                    save_dir=None, folder=None, ax=None):
    '''
    Plots mean and CI of metric distribution with preferred feature on y axis and metric value on x
    values averaged across cre lines

    metrics is a merged table of coding score metrics & model free metrics, computed using
     processing.generate_merged_table_of_coding_score_and_model_free_metrics()

    x is a column in metrics table
    xlabel is the string used for plotting
    '''
    experience_levels = utils.get_new_experience_levels()
    experience_level_colors = utils.get_experience_level_colors()

    # only look at metric values for max exp level & pref feature
    data = metrics.copy()
    data = data[(data.dominant_experience_level_cluster == data.experience_level)]

    if ax is None:
        figsize = (3, 2.5)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.barplot(data=data, y='dominant_experience_level_cluster', x=x,
                     orient='h', order=experience_levels, palette=experience_level_colors, width=0.8, alpha=0.7,
                     ax=ax, )
    # ax.legend(fontsize='x-small', bbox_to_anchor=(1, 1))
    if xlabel is None:
        xlabel = x
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Max experience level')
    ax.set_yticklabels(experience_levels, rotation=0);

    if save_dir:
        filename = 'metric_dist_for_max_exp_level_barplot_' + x
        utils.save_figure(fig, figsize, os.path.join(save_dir, folder), 'metric_distributions', filename)
    return ax


### each cre
def plot_boxplot_of_metric_value_for_pref_exp_level_by_cre(metrics, x, xlabel=None,
                                                           save_dir=None, folder=None, ax=None):
    '''
    Plots mean and CI of metric distribution with cre lines on y axis, metric value on x,
    and preferred feature indicated via hues

    metrics is a merged table of coding score metrics & model free metrics, computed using
     processing.generate_merged_table_of_coding_score_and_model_free_metrics()

    x is a column in metrics table
    xlabel is the string used for plotting
    '''
    experience_levels = utils.get_new_experience_levels()
    experience_level_colors = utils.get_experience_level_colors()
    cre_lines = utils.get_cre_lines()
    cell_type_labels = [utils.get_abbreviated_cell_type(cre_line) for cre_line in cre_lines]

    # only look at metric values for max exp level & pref feature
    data = metrics.copy()
    data = data[(data.dominant_experience_level_cluster == data.experience_level)]

    if ax is None:
        figsize = (4, 2.5)
        fig, ax = plt.subplots(figsize=figsize)
    ax = sns.boxplot(data=data, y='cre_line', x=x, showfliers=False,
                     orient='h', order=cre_lines, width=0.8, ax=ax, boxprops=dict(alpha=.7),
                     hue='dominant_experience_level_cluster', hue_order=experience_levels,
                     palette=experience_level_colors)
    ax.legend(fontsize='x-small', bbox_to_anchor=(1, 1), title='Max exp. level', title_fontsize='x-small')
    if xlabel is None:
        xlabel = x
    ax.set_xlabel(xlabel)
    ax.set_ylabel('')
    ax.set_yticklabels(cell_type_labels, rotation=0);

    if save_dir:
        filename = 'metric_dist_for_pref_exp_level_boxplot_split_by_cre_' + x
        utils.save_figure(fig, figsize, os.path.join(save_dir, folder), 'metric_distributions', filename)
    return ax


def plot_metric_distribution_for_dominant_feature_cluster_types(metrics, metric, cre_line=None,
                                                                xlabel='', title='', legend=True,
                                                                cumulative=True, step=0.05, linewidth=1,
                                                                save_dir=None, folder=None, ax=None):
    '''
    Plots a distribution of values of a given metric for cells belonging to clusters of each of the 4 types,
    defined by having a dominant feature of (images, omissions, behavioral, task).
    cluster will be cumulative if cumulative =True, otherwise standard distribution.
    Also shows rugplot for each feature type under the distribution

    metrics: dataframe where each row is one cell in one experience level, with columns for various metric values computed on each session
                plot will include the metric values for all experience levels for each cell, unless you
                limit metrics table to preferred experience level for each cell prior to passing into the function
    metric: str, column value in metrics to plot distribution of
    cre_line: str or None, if None, plot includes all cre lines, if cre line is provided, distribution will be limited
                to that cre line and the cell type will be added to the plot title and figure handle

    '''

    data = metrics.copy()
    # if cre line is provided, limit data to that cre line
    if cre_line is not None:
        data = data[data.cre_line == cre_line]
        title = title + '\n' + utils.convert_cre_line_to_cell_type(cre_line)

    if ax is None:
        figsize = (5, 5)
        fig, ax = plt.subplots(figsize=figsize)

    colors, feature_labels_dict = get_feature_colors_and_labels()
    features = list(feature_labels_dict.keys())
    feature_labels = list(feature_labels_dict.values())
    n_hues = len(features)  # there are 4 feature categories

    # y loc values for rugplot
    y_shifts = np.arange(-step, -(step * n_hues + 1), -step)

    for i, dominant_feature in enumerate(np.sort(metrics.dominant_feature.unique())):
        ax = sns.histplot(data=data[data.dominant_feature == dominant_feature], x=metric, bins=25,
                          color=colors[i], fill=False, element='step', multiple='stack', label=dominant_feature,
                          common_norm=False, common_bins=True, kde=True, cumulative=cumulative, stat='proportion',
                          linewidth=linewidth, ax=ax)
        rug_data = data[data.dominant_feature == dominant_feature][metric].values
        # manualy create rugplot
        ax.plot(rug_data, [y_shifts[i]] * len(rug_data), '|', color=colors[i])
    ax.set_ylim(ymin=-(n_hues * step) - step)
    if legend:
        ax.legend()
        sns.move_legend(ax, "upper left", title='preferred feature', fontsize='x-small', title_fontsize='x-small')
    ax.set_xlabel(xlabel)
    ax.set_title(title)

    if save_dir:
        filename = metric + '_distribution_for_cluster_types'
        if cre_line is not None:
            filename = filename + '_' + utils.convert_cre_line_to_cell_type(cre_line).split(' ')[0]
        utils.save_figure(fig, figsize, os.path.join(save_dir, folder), 'metric_distributions', filename)
    return ax


def plot_metric_distribution_for_dominant_feature_cluster_types_per_cre(metrics, metric,
                                                                        xlabel=None, title=None, linewidth=0.3,
                                                                        cumulative=True, step=0.05, legend=False,
                                                                        save_dir=None, folder=None):
    '''
    runs the plotting function plot_metric_distribution_for_dominant_feature_cluster_types
    on each cre line and places them in a single figure
    '''
    # limit metrics to the preferred experience level for each cell so each cell only counts once
    data = metrics[metrics.pref_experience_level == True]

    figsize = (15, 5)
    fig, ax = plt.subplots(1, 3, figsize=figsize)
    for i, cre_line in enumerate(utils.get_cre_lines()):
        cre_data = data[data.cre_line == cre_line]
        ax[i] = plot_metric_distribution_for_dominant_feature_cluster_types(cre_data, metric, cre_line=cre_line,
                                                                            xlabel=xlabel, title=title,
                                                                            linewidth=linewidth,
                                                                            cumulative=cumulative, step=step,
                                                                            legend=legend,
                                                                            save_dir=None, folder=None, ax=ax[i])
    fig.tight_layout()
    filename = metric + '_distribution_for_cluster_types_per_cre_line'
    utils.save_figure(fig, figsize, os.path.join(save_dir, folder), 'metric_distributions', filename)


def plot_metric_distribution_across_clusters_experience_levels(metrics_df, metric, ylabel=None,
                                                               save_dir=None, folder=None, ax=None):
    '''
    Plots metric disributions as boxplots with cluster ID on x axis and metric value on y axis,
    with one axis (row) per cre line, split & colored by experience levels

    metrics_df: dataframe containing metric values with one row for each cell_specimen_id & experience level
    metrics: string, name of column in metrics df to plot metrics for
    '''
    cre_lines = utils.get_cre_lines()
    xorder = np.sort(metrics_df['cluster_id'].unique())
    experience_levels = utils.get_experience_levels()
    experience_level_colors = utils.get_experience_level_colors()

    if ax is None:
        figsize = (10, 9)
        fig, ax = plt.subplots(3, 1, figsize=figsize, sharey=True, sharex=False)
    for i, cre_line in enumerate(cre_lines):
        data = metrics_df[metrics_df.cre_line == cre_line]
        ax[i] = sns.boxplot(data=data, x='cluster_id', y=metric, order=xorder, showfliers=False,
                            hue='experience_level', hue_order=experience_levels, palette=experience_level_colors,
                            width=0.5, boxprops=dict(alpha=.7), ax=ax[i])
        ax[i].get_legend().remove()
        ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line))
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        ax[i].spines[['right', 'top']].set_visible(False)
        ax[i].axhlines(y=0, xmin=0, xmax=1, linestyle='--', color='gray')
    ax[1].set_ylabel(ylabel)
    ax[i].set_xlabel('Cluster ID')
    ax[i].legend(bbox_to_anchor=(1, 1), fontsize='xx-small', title_fontsize='xx-small')

    plt.suptitle(ylabel, x=0.51, y=0.95)
    plt.subplots_adjust(hspace=0.5)

    if save_dir:
        filename = metric + '_across_clusters_by_experience_level'
        utils.save_figure(fig, figsize, save_dir, 'metric_distributions_for_clusters', filename)


def get_pref_experience_level_colors_for_clusters(response_metrics):

    exp_colors_dict = dict(zip(utils.get_experience_levels(), utils.get_experience_level_colors()))
    cluster_ids = np.sort(response_metrics.cluster_id.unique())
    pref_exp_for_clusters = [response_metrics[response_metrics.cluster_id==cluster_id].dominant_experience_level_cluster.values[0] if cluster_id!=10 else 'Familiar' for cluster_id in cluster_ids]
    pref_exp_colors = [exp_colors_dict[exp] for exp in pref_exp_for_clusters]
    return pref_exp_colors


def plot_difference_of_means_and_universal_CI(tukey_results, all_groups=None, group_colors=None, group_to_compare=None,
                                              as_row=False, title=None, xlabel=None, ylabel=None, color='k', ax=None):
    """Plot a universal confidence interval of each group mean

    Visualize significant differences by plotting universal confidence
    interval per group instead of all pairwise confidence intervals.
    Universal CI is computed using the Studentized range distribution statistic
    Q's critical value to compute the intervals for each group.
    The Q value is determined based on the confidence level (alpha),
    the degrees of freedom (number of samples), and the number of groups.

    A confidence interval is a range of values,
    bounded above and below the statistic's mean,
    that likely would contain an unknown population parameter.
    CI = mean +/- confidence level * (standard deviation / square root of sample size)

    Parameters
    ----------
    tukey_results: Output of statsmodels.stats.multicomp.MultiComparison across groups
        Groups included in results does not have to match the list of all groups, but must be a subset of it
        This is helpful for cases when all groups should be included in plot but not all groups exist on all plots
    all_groups : list, optional
        List of all groups to plot. If results do not exist for a particular group,
        will assign NaN values to this group and still include it on the y axis, but with no values
    group_colors : list, optional
        List of colors corresponding to the groups in all_groups to plot data with
    group_to_compare : str, optional
        if provided, plot_intervals will color code all groups that are
        significantly different from the comparison_name red, and will
        color code insignificant groups gray. Otherwise, all intervals will
        just be plotted in black.
    ax : matplotlib axis, optional
        An axis handle on which to attach the plot.
    figsize : tuple, optional
        tuple for the size of the figure generated
    xlabel : str, optional
        Name to be displayed on x axis
    ylabel : str, optional
        Name to be displayed on y axis

    Returns
    -------
    Figure
        handle to figure object containing interval plots

    """

    from statsmodels.compat.python import lzip, lrange

    if ax is None:
        if as_row:
            figsize = (6, 2)
        else:
            figsize = (2, 5)
        fig, ax = plt.subplots(figsize=figsize)
    markersize = 4

    # Get universal confidence intervals
    tukey_results._simultaneous_ci()
    # Get group means
    means = tukey_results._multicomp.groupstats.groupmean
    groups = tukey_results.groupsunique
    universal_cis = tukey_results.halfwidths

    # create dictionary of group names and means to keep track of things for plotting
    tukey_means_dict = {}
    tukey_ci_dict = {}
    if all_groups is not None:
        for idx, group in enumerate(all_groups):
            if group in groups:
                group_idx = np.where(tukey_results.groupsunique == group)[0][0]
                tukey_means_dict[group] = means[group_idx]
                tukey_ci_dict[group] = universal_cis[group_idx]
            else:
                tukey_means_dict[group] = np.nan
                tukey_ci_dict[group] = np.nan
    else:
        tukey_means_dict = dict(zip(groups, means))
        tukey_ci_dict = dict(zip(groups, universal_cis))
        all_groups = groups

    # Set values of groups and means based on sorting above
    groups = np.asarray(list(tukey_means_dict.keys()))
    means = np.asarray(list(tukey_means_dict.values()))
    universal_cis = np.asarray(list(tukey_ci_dict.values()))

    sigidx = []
    nsigidx = []
    # Get min and max values to set lims of plot
    minrange = [means[i] - universal_cis[i] for i in range(len(means))]
    maxrange = [means[i] + universal_cis[i] for i in range(len(means))]

    # If not higlighting a specific group
    if group_to_compare is None:
        # color points by their (preferred experience level) group color if provided, else single color
        if group_colors is not None:
            point_colors = group_colors
        else:
            point_colors = [color] * len(means)
        for i in range(len(means)):
            if as_row:
                ax.errorbar(i, means[i], yerr=universal_cis[i], markersize=markersize,
                            marker='o', linestyle='None', color=point_colors[i], ecolor=point_colors[i])
            else:
                ax.errorbar(means[i], i, xerr=universal_cis[i], markersize=markersize,
                            marker='o', linestyle='None', color=point_colors[i], ecolor=point_colors[i])
    # Otherwise color the highlighted group in a specific way
    else:
        # Check if group_to_compare exists in groups
        group_idx_array = np.where(groups == group_to_compare)[0]
        
        if len(group_idx_array) == 0:
            # group_to_compare not found in groups, fall back to simple plotting without CI but with color coding
            if group_colors is not None:
                colors_for_points = group_colors
            else:
                colors_for_points = [color] * len(means)
            
            if as_row:
                for i in range(len(means)):
                    ax.scatter(i, means[i], s=markersize**2, marker='o', color=colors_for_points[i], edgecolor=colors_for_points[i])
            else:
                for i in range(len(means)):
                    ax.scatter(means[i], i, s=markersize**2, marker='o', color=colors_for_points[i], edgecolor=colors_for_points[i])
        else:
            # Get group for comparison name
            midx = group_idx_array[0]
            # if group_colors is not None:
            #     color = group_colors[midx]
            #     print(color)

            colors = []  # aggregate colors for sig and non-sig measm
            # Go through means and figure out which are significant or not compared to the group to compare with
            for i in range(len(means)):
                if groups[i] == group_to_compare:
                    colors.append('blue')
                    continue
                # Do the confidence intervals for this group overlap with the group we are comparing with or not?
                if (min(maxrange[i], maxrange[midx]) - max(minrange[i], minrange[midx]) < 0):
                    sigidx.append(i)
                    colors.append('red')
                else:
                    nsigidx.append(i)
                    colors.append('gray')

            # if colors are provided, use those instead
            if group_colors is not None:
                colors = group_colors

            # Plot the group that we are comparing with, giving it its own marker style
            if as_row:
                ax.errorbar(midx, means[midx], yerr=universal_cis[midx],
                            marker='^', linestyle='None', color=colors[midx], ecolor=colors[midx], markersize=10)
                # Plot dotted line around the range for this group
                ax.plot([-1, len(all_groups)], [minrange[midx]] * 2, linestyle='--', color='0.7')
                ax.plot([-1, len(all_groups)], [maxrange[midx]] * 2, linestyle='--', color='0.7')

            else:
                ax.errorbar(means[midx], midx, xerr=universal_cis[midx],
                        marker='>', linestyle='None', color=colors[midx], ecolor=colors[midx], markersize=10)
                # Plot dotted line around the range for this group
                ax.plot([minrange[midx]] * 2, [-1, len(all_groups)], linestyle='--', color='0.7')
                ax.plot([maxrange[midx]] * 2, [-1, len(all_groups)], linestyle='--', color='0.7')

            # Plot those that are significantly different with lower alpha
            if len(sigidx) > 0:
                these_colors = [colors[idx] for idx in sigidx]
                for sigid in sigidx:
                    if as_row:
                        ax.errorbar(sigid, means[sigid],
                                    yerr=universal_cis[sigid], marker='o', markersize=markersize,
                                    linestyle='None', color=colors[sigid], ecolor=colors[sigid], alpha=0.5)
                    else:
                        ax.errorbar(means[sigid], sigid,
                                    xerr=universal_cis[sigid], marker='o', markersize=markersize,
                                    linestyle='None', color=colors[sigid], ecolor=colors[sigid], alpha=0.5)
                # connector, caplines, (vertical_lines,) = c.errorbar.lines
                # vertical_lines.set_color(these_colors)
            # Plot those that are not significantly different with same alpha
            if len(nsigidx) > 0:
                these_colors = [colors[idx] for idx in nsigidx]
                for nsigid in nsigidx:
                    if as_row:
                        ax.errorbar(nsigid, means[nsigid],
                                    yerr=universal_cis[nsigid], marker='o', markersize=markersize,
                                    linestyle='None', color=colors[nsigid], ecolor=colors[nsigid])
                    else:
                        ax.errorbar(means[nsigid], nsigid,
                                    xerr=universal_cis[nsigid], marker='o', markersize=markersize,
                                    linestyle='None', color=colors[nsigid], ecolor=colors[nsigid])

    # Set title
    if title is None:
        title = 'Multiple Comparisons Between All Pairs (Tukey)'
    ax.set_title(title)
    # Axis formatting
    r = np.nanmax(maxrange) - np.nanmin(minrange)
    # Set lims to min and max of CI ranges
    if as_row:
        ax.set_xlim([-0.5, len(groups) - 0.5])
        # ax.set_xlim([np.nanmin(minrange) - r / 10., np.nanmax(maxrange) + r / 10.])
        # Set labels for groups
        ax.set_xticks(np.arange(0, len(groups)))
        ax.set_xticklabels(groups)
        ax.set_xlabel(xlabel if xlabel is not None else '')
        ax.set_ylabel(ylabel if ylabel is not None else '')
    else:
        ax.set_ylim([-0.5, len(groups) - 0.5])
        # ax.set_xlim([np.nanmin(minrange) - r / 10., np.nanmax(maxrange) + r / 10.])
        # Set labels for groups
        ax.set_yticks(np.arange(0, len(groups)))
        ax.set_yticklabels(groups)
        ax.set_xlabel(xlabel if xlabel is not None else '')
        ax.set_ylabel(ylabel if ylabel is not None else '')
        # Flip y axis so cluster 1 is on top
        ax.invert_yaxis()

    # sns.despine(offset=10, trim=True);

    return ax


def _tukey_results_to_dataframe(tukey_results):
    """Convert a statsmodels TukeyHSDResults object into a tidy DataFrame with
    one row per pairwise cluster comparison (columns: group1, group2, meandiff,
    p-adj, lower, upper, reject)."""
    table = tukey_results.summary()
    return pd.DataFrame(table.data[1:], columns=table.data[0])


def _save_tukey_all_pairwise_stats(stats_table, save_dir, folder, filename):
    """Save the full all-pairwise Tukey HSD stats table plus a companion CSV
    documenting how to interpret it. This all-pairwise table is distinct from
    the reference-cluster comparisons used elsewhere in the paper, so the README
    is saved alongside it to make the difference explicit."""
    stats_dir = os.path.join(save_dir, folder)
    if not utils.should_save_output(stats_dir):
        return
    if not os.path.exists(stats_dir):
        os.makedirs(stats_dir)
    stats_table.to_csv(os.path.join(stats_dir, filename + '_all_pairwise_stats.csv'), index=False)

    readme = pd.DataFrame([
        ('analysis', 'Tukey HSD all-pairwise comparison of cluster means (one row per pair of clusters).'),
        ('scope', 'Computed separately within each cell type (cre line); every cluster is compared to every other cluster.'),
        ('distinct_from_paper', 'Other cluster stats in the paper compare each cluster to a single reference cluster (group_to_compare). This table instead reports ALL pairwise cluster comparisons with family-wise (Tukey) correction, and is produced when no reference cluster is specified.'),
        ('cell_type', 'Cell type (cre line) the comparison was computed within (or "all" when not split by cre line).'),
        ('group1', 'Cluster ID of the first cluster in the pair.'),
        ('group2', 'Cluster ID of the second cluster in the pair.'),
        ('meandiff', 'Difference in mean metric value (group2 mean minus group1 mean).'),
        ('p-adj', 'Tukey family-wise-corrected p-value for the difference in means.'),
        ('lower', 'Lower bound of the 95% simultaneous confidence interval on meandiff.'),
        ('upper', 'Upper bound of the 95% simultaneous confidence interval on meandiff.'),
        ('reject', 'True if the null hypothesis of equal means is rejected at alpha=0.05 (clusters differ significantly).'),
    ], columns=['field', 'description'])
    readme.to_csv(os.path.join(stats_dir, filename + '_all_pairwise_stats_README.csv'), index=False)


def plot_tukey_diff_in_means_for_metric(response_metrics, metric, cluster_meta=None, title='', xlabel=None, lims=None,
                                        split_by_cre=True, match_clusters=True, min_cluster_fraction=None,
                                        horiz=False, group_to_compare=None, pref_exp_level=False, save_dir=None, stats_dir=None, ax=None,
                                        line_val=None):
    '''
    Runs Tukey HSD multiple comparisons test across clusters
    Averages metric value across experience level before computing stats, unless
    pref_exp_level is True, in which case it will select the preferred experience level per cluster before running stats,
    and color points based on their preferred experience level.
    Otherwise plots significant differences in red, and cluster for group_to_compare in blue, NS diffs in gray

    Generates plots for each cre line and across cre lines

    response_metrics: table of coding score metrics for all cells & experience levels
    metric: metric to plot and compute stats for, must be column in response_metrics
    title: title for plot
    group_to_compare: cluster_id to show multicomp stats against, will draw dashed lines around confidence intervals for this cluster
                        If None, will not draw CI bounds
    '''

    suffix = ''
    cre_lines = utils.get_cre_lines()

    own_fig = ax is None

    if xlabel is None:
        xlabel = metric

    if pref_exp_level == True:
        pref_exp_response_metrics = response_metrics[
            (response_metrics.experience_level == response_metrics.dominant_experience_level_cluster)]
        response_metrics_clean = pref_exp_response_metrics.dropna(subset=[metric])
        colors = get_pref_experience_level_colors_for_clusters(response_metrics)

    else:
        response_metrics_clean = response_metrics.dropna(subset=[metric])
        colors = None

    # get list of all clusters so that all are plotted on each cre specific plot
    order = np.sort(response_metrics.cluster_id.unique())

    cluster_colors_dict = get_cluster_colors_dict()


    # if match_clusters is False, set axis widths to be proportional to the number of clusters per cre
    cre_widths = []
    if cluster_meta is not None and min_cluster_fraction is not None:
        for i, cre_line in enumerate(cre_lines):
            sub = cluster_meta[cluster_meta.cre_line == cre_line]
            cluster_totals = sub.cluster_id.value_counts()
            keep = cluster_totals[cluster_totals / cluster_totals.sum() >= min_cluster_fraction].index
            cre_widths.append(len(keep)*0.5)    


    # when no reference cluster is used, collect the full all-pairwise Tukey comparisons to save out
    all_pairwise_stats = []

    if split_by_cre:
        if own_fig:
            if horiz:
                if not match_clusters:
                    figsize = (8, 2.5)
                    fig, ax = plt.subplots(1, len(cre_lines), figsize=figsize, sharey=True, sharex=match_clusters, gridspec_kw={'width_ratios': cre_widths})
                    suffix = suffix+'_matched'
                else:
                    figsize = (20, 2.5)
                    fig, ax = plt.subplots(1, len(cre_lines), figsize=figsize, sharey=True, sharex=match_clusters)
                suffix = suffix + '_horiz'
            else:
                suffix = ''
                figsize = (6, 6)
                fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True, sharex=True)


        for i, cre_line in enumerate(cre_lines):
            data = response_metrics_clean[response_metrics_clean.cre_line == cre_line]
            # if cluster_meta is provided, limit data to clusters over a size threshold
            if cluster_meta is not None and min_cluster_fraction is not None:
                sub = cluster_meta[cluster_meta.cre_line == cre_line]
                cluster_totals = sub.cluster_id.value_counts()
                keep = cluster_totals[cluster_totals / cluster_totals.sum() >= min_cluster_fraction].index
                if cre_line == 'Slc17a7-IRES2-Cre':
                    keep = keep.append(pd.Index([12]))
                data = data[data.cluster_id.isin(keep)]

            colors = get_pref_experience_level_colors_for_clusters(data)

            if match_clusters == False: 
                order = np.sort(data.cluster_id.unique())
        

            multi_comp = MultiComparison(data[metric], data['cluster_id'])
            tukey_results = multi_comp.tukeyhsd()
            if group_to_compare is None:
                cre_stats = _tukey_results_to_dataframe(tukey_results)
                cre_stats.insert(0, 'cell_type', utils.convert_cre_line_to_cell_type(cre_line))
                all_pairwise_stats.append(cre_stats)
            if horiz:
                ax[i] = plot_difference_of_means_and_universal_CI(tukey_results, all_groups=order,
                                                                  group_to_compare=group_to_compare,
                                                                  group_colors=colors, color='k', as_row=True,
                                                                  title=utils.convert_cre_line_to_cell_type(cre_line),
                                                                  ylabel=xlabel, xlabel='Cluster ID', ax=ax[i])
                if line_val is not None:
                    ax[i].axhline(y=line_val, xmin=0, xmax=1, color='gray', linestyle='--', linewidth=1)
                if i > 0:
                    ax[i].set_ylabel('')
                if lims is not None:
                    ax[i].set_ylim(lims)
                if own_fig:
                    plt.subplots_adjust(hspace=0.3, wspace=0.05)
            else:
                ax[i] = plot_difference_of_means_and_universal_CI(tukey_results, all_groups=order,
                                                              group_to_compare=group_to_compare,
                                                              group_colors=colors, color='k', as_row=False,
                                                              title=utils.convert_cre_line_to_cell_type(cre_line),
                                                              xlabel=xlabel, ylabel='Cluster ID', ax=ax[i])
                if line_val is not None:
                    ax[i].axvline(x=line_val, ymin=0, ymax=1, color='gray', linestyle='--', linewidth=1)
                if i > 0:
                    ax[i].set_ylabel('')
                if i != 1:
                    ax[i].set_xlabel('')
                if lims is not None:
                    ax[i].set_xlim(lims)
                if own_fig:
                    plt.subplots_adjust(hspace=0.3, wspace=0.2)
            
            colors = [cluster_colors_dict[k] for k in order]
            ax[i].set_xticklabels(order)
            for tick, color in zip(ax[i].get_xticklabels(), colors):
                tick.set_color(color)

    else:
        multi_comp = MultiComparison(response_metrics_clean[metric], response_metrics_clean['cluster_id'])
        tukey_results = multi_comp.tukeyhsd()
        if group_to_compare is None:
            across_stats = _tukey_results_to_dataframe(tukey_results)
            across_stats.insert(0, 'cell_type', 'all')
            all_pairwise_stats.append(across_stats)
        if horiz:
            figsize = (6, 2)
            fig, ax = plt.subplots(figsize=figsize)
            plot_difference_of_means_and_universal_CI(tukey_results, group_to_compare=group_to_compare, all_groups=None,
                                                      group_colors=colors, color='k', title=title, as_row=True,
                                                      ylabel=xlabel, xlabel='Cluster ID', ax=ax)

        else:
            figsize = (2, 5)
            fig, ax = plt.subplots(figsize=figsize)
            plot_difference_of_means_and_universal_CI(tukey_results, group_to_compare=group_to_compare, all_groups=None,
                                                      group_colors=colors, color='k', title=title,
                                                      xlabel=xlabel, ylabel='Cluster ID', ax=ax)

    filename = metric + 'dif_of_means_pref_exp_' + str(pref_exp_level) + '_split_by_cre_' + str(split_by_cre) + suffix

    # when no reference cluster is used, save the full all-pairwise Tukey stats table + interpretation README.
    # stats saving is decoupled from figure saving so composites can capture the per-panel stats
    # (pass stats_dir -> written there directly) without re-saving the standalone figure.
    if group_to_compare is None and (save_dir is not None or stats_dir is not None) and len(all_pairwise_stats) > 0:
        stats_table = pd.concat(all_pairwise_stats, ignore_index=True)
        if stats_dir is not None:
            _save_tukey_all_pairwise_stats(stats_table, stats_dir, '', filename)
        else:
            _save_tukey_all_pairwise_stats(stats_table, save_dir, 'response_metrics', filename)

    if save_dir and own_fig:
        utils.save_figure(fig, figsize, save_dir, 'response_metrics', filename)

    return ax


def plot_mean_distributions_for_metric(response_metrics, metric, title='', xlabel=None,
                                       pref_exp_level=False, all_exp_levels=False, split_by_cre=True, save_dir=None):
    '''
    Plot pointplot for distriution of metric across clusters. One plot with split axes for each cre line, one across cre lines.
    if pref_exp_level is True, will select the preferred experience level per cluster before running stats,
    and color points based on their preferred experience level.
    if all_exp_levels is True, will plot each experience level in a different color
    If both pref_exp_level and all_exp_levels are True, pref_exp_level wins

    response_metrics: table of coding score metrics for all cells & experience levels
    metric: metric to plot and compute stats for, must be column in response_metrics
    '''

    # get list of all clusters so that all are plotted on each cre specific plot
    all_groups = np.sort(response_metrics.cluster_id.unique())

    if pref_exp_level == True:
        pref_exp_response_metrics = response_metrics[
            (response_metrics.experience_level == response_metrics.dominant_experience_level_cluster)]
        response_metrics_clean = pref_exp_response_metrics.dropna(subset=[metric])
        colors = get_pref_experience_level_colors_for_clusters(response_metrics)

    else:
        response_metrics_clean = response_metrics.dropna(subset=[metric])
        colors = np.repeat('gray', len(all_groups))

    if xlabel is None:
        xlabel = metric

    if split_by_cre:
        figsize = (8, 5)
        fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True, sharex=True)
        for i, cre_line in enumerate(utils.get_cre_lines()):
            response_metrics_cre = response_metrics_clean[response_metrics_clean.cre_line == cre_line]

            if all_exp_levels:
                hue_order = utils.get_experience_levels()
                colors = utils.get_experience_level_colors()
                ax[i] = sns.pointplot(data=response_metrics_cre, x=metric, y='cluster_id',
                                      hue='experience_level', hue_order=hue_order, palette=colors,
                                      orient='h', order=all_groups, dodge=0.3, join=False, ax=ax[i])
                ax[i].get_legend().remove()
            else:
                ax[i] = sns.pointplot(data=response_metrics_cre, x=metric, y='cluster_id', palette=colors,
                                      orient='h', order=all_groups, dodge=0.3, join=False, ax=ax[i])
            if i == 1:
                ax[i].set_xlabel(xlabel)
            else:
                ax[i].set_xlabel('')
            if i > 0:
                ax[i].set_ylabel('')
            else:
                ax[i].set_ylabel('Cluster ID')
            ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3])
        plt.suptitle(title, x=0.52, y=1, fontsize=18)
        plt.subplots_adjust(hspace=0.4, wspace=0.2)

    else:
        fig, ax = plt.subplots(figsize=(2, 5))
        if all_exp_levels:
            hue_order = utils.get_experience_levels()
            colors = utils.get_experience_level_colors()
            ax = sns.pointplot(data=response_metrics_clean, x=metric, y='cluster_id',
                               hue='experience_level', hue_order=hue_order, palette=colors,
                               orient='h', order=all_groups, dodge=0.3, join=False, ax=ax)
            ax.get_legend().remove()
        else:
            ax = sns.pointplot(data=response_metrics_clean, x=metric, y='cluster_id', palette=colors,
                               orient='h', order=all_groups, dodge=0.3, join=False, ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Cluster ID')
        ax.set_title(title)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, 'response_metrics',
                          metric + '_pref_exp_' + str(pref_exp_level) + '_all_exp_' + str(
                              all_exp_levels) + '_split_by_cre_' + str(split_by_cre))

    return ax


def plot_diff_of_means_cre_as_col_clusters_as_rows(cluster_meta, response_metrics, metric, label='',
                                                   pref_exp_level=True,  group_to_compare=4, save_dir=None):
    '''
    plots the average +/- CI value for a given metric for each cluster (as rows) for each cre line (as cols)
    determines significance of each clusters mean relative to the "group_to_compare" that is provided
    points that are not significantly different than this cluster are solid points,
    points that are significantly different are given an alpha value
    plots gray dotted lines around the confidence interval for the selected cluster to compare for each cre line

'''

    from statsmodels.compat.python import lzip, lrange

    cre_lines = utils.get_cre_lines()

    cluster_order = None
    if cluster_order is not None:
        clusters = cluster_order.copy()
    else:
        clusters = np.sort(cluster_meta.cluster_id.unique())

    if pref_exp_level == True:
        pref_exp_response_metrics = response_metrics[
            (response_metrics.experience_level == response_metrics.dominant_experience_level_cluster)]
        response_metrics_clean = pref_exp_response_metrics.dropna(subset=[metric])
        colors = get_pref_experience_level_colors_for_clusters(response_metrics)

    else:
        response_metrics_clean = response_metrics.dropna(subset=[metric])
        colors = None

    # get list of all clusters so that all are plotted on each cre specific plot
    # all_groups = np.sort(response_metrics.cluster_id.unique())
    all_groups = clusters

    figsize = (4, 10)
    fig, ax = plt.subplots(12, 3, figsize=figsize, sharey=True, sharex=True)
    ax = ax.ravel()

    for cre, cre_line in enumerate(utils.get_cre_lines()):

        response_metrics_cre = response_metrics_clean[response_metrics_clean.cre_line == cre_line]
        multi_comp = MultiComparison(response_metrics_cre[metric], response_metrics_cre['cluster_id'])
        tukey_results = multi_comp.tukeyhsd()

        # Get universal confidence intervals
        tukey_results._simultaneous_ci()
        # Get group means
        means = tukey_results._multicomp.groupstats.groupmean
        groups = tukey_results.groupsunique
        universal_cis = tukey_results.halfwidths

        # create dictionary of group names and means to keep track of things for plotting
        tukey_means_dict = {}
        tukey_ci_dict = {}
        if all_groups is not None:
            for idx, group in enumerate(all_groups):
                if group in groups:
                    group_idx = np.where(tukey_results.groupsunique == group)[0][0]
                    tukey_means_dict[group] = means[group_idx]
                    tukey_ci_dict[group] = universal_cis[group_idx]
                else:
                    tukey_means_dict[group] = np.nan
                    tukey_ci_dict[group] = np.nan
        else:
            tukey_means_dict = dict(zip(groups, means))
            tukey_ci_dict = dict(zip(groups, universal_cis))
            all_groups = groups

        # Set values of groups and means based on sorting above
        groups = np.asarray(list(tukey_means_dict.keys()))
        means = np.asarray(list(tukey_means_dict.values()))
        universal_cis = np.asarray(list(tukey_ci_dict.values()))

        # Get min and max values to set lims of plot
        minrange = [means[i] - universal_cis[group_to_compare - 1] for i in range(len(means))]
        maxrange = [means[i] + universal_cis[group_to_compare - 1] for i in range(len(means))]

        markersize = 4

        sigidx = []
        nsigidx = []
        # Go through means and figure out which are significant or not compared to the group to compare with
        for m in range(len(means)):
            # Do the confidence intervals for this group overlap with the group we are comparing with or not?
            if (min(maxrange[m], maxrange[group_to_compare - 1]) - max(minrange[m],
                                                                       minrange[group_to_compare - 1]) < 0):
                sigidx.append(m)
            else:
                nsigidx.append(m)

        # plot percent in each cluster as text
        for c, group in enumerate(all_groups):

            i = (len(cre_lines) * c) + cre
            # each cre line
            if c == 0:
                ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3], fontsize=14)  # .split(' ')[0])

            if group == group_to_compare:  # If the current cluster is the one we are comparing to, make it look special
                # Plot the group that we are comparing with, giving it its own marker style
                ax[i].errorbar(means[c], 0, xerr=universal_cis[c],
                               marker='>', linestyle='None', color=colors[c], ecolor=colors[c],
                               markersize=markersize + 2)
                # Plot dotted line around the range for this group
                # ax.plot([minrange[c]] * 2, [-1, len(all_groups)], linestyle='--', color='0.7')
                # ax.plot([maxrange[c]] * 2, [-1, len(all_groups)], linestyle='--', color='0.7')
            elif c in sigidx:  # if the current cluster is not significantly different, plot it a certian way
                ax[i].errorbar(means[c], 0,
                               xerr=universal_cis[c], marker='o', markersize=markersize,
                               linestyle='None', color=colors[c], ecolor=colors[c], alpha=0.3)
            elif c in nsigidx:  # if its not significantly different, dont use alpha
                ax[i].errorbar(means[c], 0,
                               xerr=universal_cis[c], marker='o', markersize=markersize,
                               linestyle='None', color=colors[c], ecolor=colors[c])

            ax[i].set_xlim(-0.05, 1.05)
            ax[i].set_xticks((0, 0.5, 1))

            # plot confidence intervals for cluster of interest
            ax[i].axvline(x=minrange[group_to_compare - 1], ymin=0, ymax=1, linestyle='--', color='gray', linewidth=0.5)
            ax[i].axvline(x=maxrange[group_to_compare - 1], ymin=0, ymax=1, linestyle='--', color='gray', linewidth=0.5)
            # plot 0.5 and 1 lines
            # ax[i].axvline(x=0.5, ymin=0, ymax=1, linestyle='--', color='gray')
            # ax[i].axvline(x=1, ymin=0, ymax=1, linestyle='--', color='gray')

            # if c == len(order)-1:
            #     ax[i].set_xlabel(utils.convert_cre_line_to_cell_type(cre_line)[:3], fontsize=14)

            # set up ticklabels
            if cre == 0:  # y ticks on first col, plus cluster label
                ax[i].set_ylabel(str(group), rotation=0, fontsize=14, ha='right', va='center')

            if c == len(all_groups) - 1:  # xticks on bottom row
                ax[i].tick_params(which='both', bottom=True, top=False, right=False, left=False,
                                  labelbottom=True, labeltop=False, labelright=False, labelleft=False)
                sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=False, offset=None, trim=False)
                ax[i].set_xticks((0, 0.5, 1))
                ax[i].set_xticklabels([0, 0.5, 1], fontsize=14)
            else:
                ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False,
                                  labelbottom=False, labeltop=False, labelright=False, labelleft=False)
                sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=True, offset=None, trim=False)

    ax[i - 1].set_xlabel(label)

    # ax[int(len(order)/2)*3].set_ylabel('Percent of cells in each cluster', ha='center', fontsize=16, va='bottom')
    # ax[0].set_ylabel('Cluster ID')
    # sns.despine(fig=fig, top=True, right=True, left=False, bottom=False, offset=None, trim=False)

    plt.subplots_adjust(hspace=0.2, wspace=0.2)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, 'response_metrics',
                          metric + '_diff_cre_as_col_clust_as_row')


def plot_cluster_metrics_cre_as_col_clusters_as_rows(cluster_meta, response_metrics,
                                                     metric='lifetime_sparseness',
                                                     label='Image selectivity',
                                                     cluster_order=None, save_dir=None):
    '''
    plots boxplot of given metric for each exp level for each cluster (as rows) for each cre line (as cols)
'''

    if cluster_order is not None:
        clusters = cluster_order.copy()
    else:
        clusters = np.sort(cluster_meta.cluster_id.unique())

    figsize = (4, 10)
    fig, ax = plt.subplots(12, 3, figsize=figsize, sharey=True, sharex=True)
    ax = ax.ravel()

    experience_levels = utils.get_experience_levels()
    experience_level_colors = utils.get_experience_level_colors()

    cre_lines = utils.get_cre_lines()
    for cre, cre_line in enumerate(cre_lines):

        response_metrics_cre = response_metrics[response_metrics.cre_line == cre_line]

        # plot percent in each cluster as text
        for c, cluster_id in enumerate(clusters):

            i = (len(cre_lines) * c) + cre
            # each cre line
            if c == 0:
                ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line)[:3], fontsize=14)  # .split(' ')[0])

            ax[i] = sns.boxplot(data=response_metrics_cre[response_metrics_cre.cluster_id == cluster_id],
                                y='cluster_id', x=metric, showfliers=False, orient='h',
                                hue='experience_level', hue_order=experience_levels, palette=experience_level_colors,
                                width=0.5, boxprops=dict(alpha=.7), ax=ax[i])

            ax[i].get_legend().remove()

            ax[i].set_xlabel('')
            ax[i].set_ylabel('')

            ax[i].axvline(x=0.5, ymin=0, ymax=1, linestyle='--', color='gray', linewidth=0.75)

            # set up ticklabels
            if cre == 0:  # y ticks on first col, plus cluster label
                ax[i].set_ylabel(str(cluster_id), rotation=0, fontsize=14, ha='right', va='center')

            if c == len(clusters) - 1:  # xticks on bottom row
                ax[i].tick_params(which='both', bottom=True, top=False, right=False, left=False,
                                  labelbottom=True, labeltop=False, labelright=False, labelleft=False)
                sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=False, offset=None, trim=False)
                ax[i].set_xticks((0, 0.5, 1))
                ax[i].set_xticklabels([0, 0.5, 1], fontsize=14)
            else:
                ax[i].tick_params(which='both', bottom=False, top=False, right=False, left=False,
                                  labelbottom=False, labeltop=False, labelright=False, labelleft=False)
                sns.despine(ax=ax[i], top=True, right=True, left=False, bottom=True, offset=None, trim=False)

    ax[i - 1].set_xlabel(label)

    plt.subplots_adjust(hspace=0.2, wspace=0.2)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, 'response_metrics',
                          metric + '_dist_cre_as_col_clust_as_row')


########## kernels for clusters ##########


def plot_cluster_kernel_overlays_by_experience(
    weights_df,
    run_params,
    kernels_to_plot=None,
    linewidth=1,
    share_y_across="col",
    cell_type=None,
    show_all_clusters=False,
    min_cluster_fraction=0.04,
):
    """
    Plot mean kernel weights with one row per cluster and one column per kernel.
    Each panel overlays experience-level traces in color.

    cell_type: if given (e.g. "Excitatory"), restrict traces to that cell type.
    show_all_clusters: when cell_type is set, if False (default) only show
        clusters that have any cells of that cell type; if True, show every
        cluster but blank rows where the cluster has fewer than
        min_cluster_fraction of that cell type's total cells.
        In both cases, clusters are ordered by descending within-cell-type
        fraction (largest first).
    share_y_across: "col" (default) or "row".
    """
    if kernels_to_plot is None:
        kernels_to_plot = ["all-images", "omissions", "hits", "misses", "running", "pupil", "licks"]

    df = weights_df.copy()
    df = df[df["cluster_id"].notna() & df["experience_level"].notna()]

    clusters_to_blank = set()
    if cell_type is not None:
        df_ct = df[df["cell_type"] == cell_type]
        ct_total = len(df_ct)
        cluster_counts = df_ct.groupby("cluster_id").size()
        cluster_fraction = (cluster_counts / ct_total) if ct_total > 0 else cluster_counts * 0
        if show_all_clusters:
            all_clusters = np.sort(df["cluster_id"].unique())
            cluster_fraction_all = pd.Series(0.0, index=all_clusters)
            cluster_fraction_all.loc[cluster_fraction.index.values] = cluster_fraction.values
            clusters = cluster_fraction_all.sort_values(ascending=False).index.values
            if ct_total > 0:
                clusters_to_blank = {
                    cid for cid in clusters
                    if cluster_counts.get(cid, 0) / ct_total < min_cluster_fraction
                }
            else:
                clusters_to_blank = set(clusters)
        else:
            clusters = cluster_fraction.sort_values(ascending=False).index.values
        df = df_ct
    else:
        clusters = np.sort(df["cluster_id"].unique())

    g_exp = globals().get("experience_levels")
    available = df["experience_level"].unique()
    ordered_exp = (
        [l for l in g_exp if l in available]
        if g_exp is not None
        else sorted(df["experience_level"].dropna().unique())
    )

    exp_colors = utils.get_experience_level_colors()
    color_map = {lvl: exp_colors[i % len(exp_colors)] for i, lvl in enumerate(ordered_exp)}

    n_rows, n_cols = len(clusters), len(kernels_to_plot)

    def _kernel_timestamps(name):
        key = "image0" if name == "all-images" else name
        if key not in run_params["kernels"]:
            return None
        kp = run_params["kernels"][key]
        ts = np.round(np.arange(kp["offset"], kp["offset"] + kp["length"], 1 / 31.0), 2)
        return ts[:-1] if "image" in name else ts

    def _pad_or_trim(arr, n):
        a = np.asarray(arr)
        return a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)), constant_values=np.nan)

    def _interval_sec(ts):
        m = np.max(ts)
        return 0.2 if m < 0.7 else (0.5 if m < 1 else 1)

    def _width_ratio(name):
        ts = _kernel_timestamps(name)
        duration = float(ts[-1] - ts[0]) if ts is not None and len(ts) > 0 else 0.0
        return 1 if duration > 1.5 else 0.75

    width_ratios = [_width_ratio(k) for k in kernels_to_plot]
    fig_w = sum(width_ratios) * 1.4
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(fig_w, n_rows),
        sharex=False, sharey=share_y_across, squeeze=False,
        gridspec_kw={"width_ratios": width_ratios},
    )

    for r, cluster_id in enumerate(clusters):
        if cluster_id in clusters_to_blank:
            for c in range(n_cols):
                axes[r, c].axis("off")
            continue

        cluster_df = df[df["cluster_id"] == cluster_id]
        for c, kernel_name in enumerate(kernels_to_plot):
            ax = axes[r, c]
            weight_col = f"{kernel_name}_weights"
            timestamps = _kernel_timestamps(kernel_name)
            if weight_col not in cluster_df.columns or timestamps is None or len(timestamps) == 0:
                ax.axis("off")
                continue

            target_len = len(timestamps)
            xlim_seconds = [min(float(timestamps[0]), -0.01), float(timestamps[-1])]
            omitted = kernel_name == "omissions"
            change = kernel_name in ["hits", "misses"]

            for exp_level in ordered_exp:
                exp_df = cluster_df[cluster_df["experience_level"] == exp_level]
                traces = [
                    _pad_or_trim(v, target_len) for v in exp_df[weight_col].values
                    if v is not None and not (isinstance(v, float) and np.isnan(v))
                ]
                if not traces:
                    continue
                traces = np.vstack(traces)


                ax = utils.plot_mean_trace(
                    traces, timestamps,
                    ylabel="Kernel weights", legend_label=exp_level,
                    color=color_map[exp_level],
                    interval_sec=_interval_sec(timestamps),
                    xlim_seconds=xlim_seconds, linewidth=linewidth, alpha=0.25, ax=ax,
                )

            if kernel_name not in ["licks", "running", "pupil"]:
                if cluster_id not in clusters_to_blank:
                    ax = utils.plot_flashes_on_trace(ax, timestamps, change=change, omitted=omitted, linewidth=1.5)
            ax.set_xlim(*xlim_seconds)

            if r == 0:
                ax.set_title(kernel_name, fontsize=10)
            ax.set_ylabel(f"{int(cluster_id)}" if c == 0 else "", rotation=0, ha="right",
                          va="center", fontsize=12, labelpad=18)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            for spine in ax.spines.values():
                spine.set_visible(False)

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            if not ax.axison or len(ax.lines) == 0:
                continue
            xlim = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            x_range = xlim[1] - xlim[0]
            y_sb_len = (ymax - ymin) / 4
            x_sb_y = xlim[0] - x_range * 0.08

            if share_y_across != "row" or c == 0:
                ax.plot([x_sb_y, x_sb_y], [ymin, ymin + y_sb_len], color="k", linewidth=1.5, clip_on=False)
                ax.text(x_sb_y - x_range * 0.02, ymin + y_sb_len / 2, f"{y_sb_len:.3f}",
                        ha="right", va="center", fontsize=8, clip_on=False)

            if r == n_rows - 1:
                x_sb_len = min(0.5, x_range * 0.45)
                trans = ax.get_xaxis_transform()
                ax.plot([xlim[0], xlim[0] + x_sb_len], [-0.1, -0.1], color="k", linewidth=1.5,
                        transform=trans, clip_on=False)
                ax.text(xlim[0] + x_sb_len / 2, -0.17, f"{x_sb_len:.1f} s",
                        ha="center", va="top", fontsize=8, transform=trans, clip_on=False)

    plt.subplots_adjust(wspace=0.3, hspace=0.3)
    fig.text(0.005, 0.5, "Cluster ID", va="center", rotation="vertical", fontsize=11)
    suptitle = "Cluster average kernel weights"
    if cell_type is not None:
        suptitle += f" - {cell_type}"
    fig.suptitle(suptitle, y=0.93, fontsize=12)
    return fig, axes

def prepare_and_plot_concatenated_image_kernels(
    kernel_names,
    weights_df,
    run_params,
    experience_levels=None,
    row_condition='cluster_id',
    col_condition='experience_level',
    vmax=0.002,
    xlabel='Time (s)',
    suptitle=None,
    plot=True,
    split_by_cell_type=False,
    cell_types_to_plot=None,
):
    """
    Reformat weights into per-experience concatenated kernels and optionally plot.

    Returns
    -------
    reformatted_weights_df : pd.DataFrame
        One row per (cluster_id, cell_type, cell_specimen_id), one column per experience level.
    melted_weights_df : pd.DataFrame
        Long-form dataframe with '<kernel_name>_weights' used by GLM plotting code.
    run_params_tmp : dict
        Copy of run_params with a kernel definition for the plotted kernel.
    """
    import copy
    import visual_behavior.visualization.ophys.glm_example_plots as gep

    index_cols = ['cluster_id', 'cell_type', 'cell_specimen_id']

    if 'concatenated_images' in kernel_names:
        kernel_cols = [f'image{i}_weights' for i in range(8)]
        required_cols = index_cols + ['experience_level'] + kernel_cols
        kernel_name = 'concatenated_image'
        # per-cell coding score for the concatenated image kernels is the combined
        # 'all-images' coding score (same column Figure 4 uses)
        coding_source_cols = ['all-images']
    else:
        kernel_name = '_'.join(kernel_names) if len(kernel_names) > 1 else kernel_names[0]
        kernel_cols = [f'{name}_weights' for name in kernel_names]
        required_cols = kernel_cols + index_cols + ['experience_level']
        # each plotted kernel has a coding-score column named like the kernel (e.g.
        # 'omissions', 'hits', 'misses'); for multiple kernels they are summed into one
        # combined coding score
        coding_source_cols = list(kernel_names)

    # carry the real per-cell coding score(s) through the reformatting so the coding-score
    # heatmap shows true values instead of a placeholder. Keep only columns that exist.
    coding_source_cols = [c for c in coding_source_cols if c in weights_df.columns]
    has_coding_score = len(coding_source_cols) > 0
    required_cols = required_cols + [c for c in coding_source_cols if c not in required_cols]

    weights_subset = weights_df[required_cols].copy()
    weights_subset = weights_subset.dropna(subset=index_cols + ['experience_level'])

    if experience_levels is not None:
        ordered_experience_levels = [
            level for level in experience_levels
            if level in weights_subset['experience_level'].unique()
        ]
    else:
        ordered_experience_levels = sorted(weights_subset['experience_level'].dropna().unique())

    weights_subset['experience_level'] = pd.Categorical(
        weights_subset['experience_level'],
        categories=ordered_experience_levels,
        ordered=True,
    )
    weights_subset = weights_subset.sort_values(index_cols + ['experience_level'])

    weights_unique = weights_subset.drop_duplicates(
        subset=index_cols + ['experience_level'],
        keep='first',
    )

    def _concat_kernels(row, cols):
        arrays = []
        for col in cols:
            value = row[col]
            if value is None:
                continue
            if isinstance(value, float) and np.isnan(value):
                continue
            arrays.append(np.asarray(value))
        return np.concatenate(arrays) if len(arrays) > 0 else np.array([])

    weights_unique[f'{kernel_name}_weights'] = weights_unique.apply(
        _concat_kernels,
        axis=1,
        cols=kernel_cols,
    )

    weights_unique['kernel_length'] = weights_unique[f'{kernel_name}_weights'].apply(len)
    nonzero_lengths = weights_unique.loc[weights_unique['kernel_length'] > 0, 'kernel_length']
    expected_kernel_length = int(nonzero_lengths.mode().iloc[0])
    weights_valid = weights_unique[weights_unique['kernel_length'] == expected_kernel_length].copy()

    n_required_levels = len(ordered_experience_levels)
    level_counts = weights_valid.groupby(index_cols)['experience_level'].nunique()
    complete_index = level_counts[level_counts == n_required_levels].index

    weights_complete = (
        weights_valid
        .set_index(index_cols)
        .loc[complete_index]
        .reset_index()
    )

    reformatted_weights_df = (
        weights_complete
        .pivot_table(
            index=index_cols,
            columns='experience_level',
            values=f'{kernel_name}_weights',
            aggfunc='first',
        )
        .reindex(columns=ordered_experience_levels)
        .reset_index()
    )

    melted_weights_df = reformatted_weights_df.melt(
        id_vars=['cell_specimen_id', 'cluster_id', 'cell_type'],
        value_vars=ordered_experience_levels,
    )
    melted_weights_df = melted_weights_df.rename(
        columns={
            'variable': 'experience_level',
            'value': f'{kernel_name}_weights',
        }
    )
    melted_weights_df[f'{kernel_name}_weights'] = melted_weights_df[f'{kernel_name}_weights'].apply(np.asarray)

    # attach the real per-cell coding score, pivoted/melted in parallel with the weights so
    # each cell's (weights, coding score) pair stays aligned per experience level. The
    # plotting function expects the coding-score column to hold the same (negative) values
    # as Figure 4, since it computes sqrt(value * -1). For multiple kernels the per-kernel
    # coding scores are summed into one combined score. A coding score of 0 renders blank
    # (vs NaN, which the plotting function's dropna would drop -- crashing if a whole group
    # were NaN, as happened with the all-NaN placeholder).
    if has_coding_score:
        weights_complete = weights_complete.copy()
        # default sum is skipna with min_count=0, so an all-NaN row becomes 0 (never NaN)
        weights_complete['_coding_score'] = weights_complete[coding_source_cols].sum(axis=1)
        coding_pivot = (
            weights_complete
            .pivot_table(
                index=index_cols,
                columns='experience_level',
                values='_coding_score',
                aggfunc='first',
            )
            .reindex(columns=ordered_experience_levels)
            .reset_index()
        )
        melted_coding = coding_pivot.melt(
            id_vars=['cell_specimen_id', 'cluster_id', 'cell_type'],
            value_vars=ordered_experience_levels,
        ).rename(columns={'variable': 'experience_level', 'value': kernel_name})
        melted_weights_df = melted_weights_df.merge(
            melted_coding,
            on=['cell_specimen_id', 'cluster_id', 'cell_type', 'experience_level'],
            how='left',
        )
        melted_weights_df[kernel_name] = melted_weights_df[kernel_name].fillna(0)
    else:
        # no coding-score columns available; 0 -> blank bars and avoids the dropna crash
        melted_weights_df[kernel_name] = 0

    run_params_tmp = copy.deepcopy(run_params)

    # Define kernel timing using onset/length logic consistent with glm plotting code.
    if len(kernel_names) == 1 and kernel_names[0] in run_params['kernels']:
        run_params_tmp['kernels'][kernel_name] = copy.deepcopy(run_params['kernels'][kernel_names[0]])
    elif 'concatenated_images' in kernel_names:
        # Concatenated image kernels are synthetic; use image0 timing as base.
        image0_offset = run_params['kernels']['image0']['offset']
        image0_length = run_params['kernels']['image0']['length']
        run_params_tmp['kernels'][kernel_name] = {
            'offset': image0_offset,
            'length': image0_length * 8,
        }
    else:
        # Concatenation of multiple kernels is synthetic.
        # Use the first kernel onset and summed durations as an explicit convention.
        offsets = [run_params['kernels'][name]['offset'] for name in kernel_names if name in run_params['kernels']]
        lengths = [run_params['kernels'][name]['length'] for name in kernel_names if name in run_params['kernels']]
        run_params_tmp['kernels'][kernel_name] = {
            'offset': offsets[0] if len(offsets) > 0 else 0,
            'length': np.sum(lengths) if len(lengths) > 0 else expected_kernel_length / 31.0,
        }

    # Compute expected bins exactly like plot_weights_and_coding_score_heatmaps_for_experience_levels_main_figure.
    kernel_for_timestamps = 'image0' if kernel_name == 'all-images' else kernel_name
    timestamps = np.arange(
        run_params_tmp['kernels'][kernel_for_timestamps]['offset'],
        run_params_tmp['kernels'][kernel_for_timestamps]['offset'] + run_params_tmp['kernels'][kernel_for_timestamps]['length'],
        1 / 31.0,
    )
    timestamps = np.round(timestamps, 2)
    if 'image' in kernel_name:
        timestamps = timestamps[:-1]
    expected_plot_bins = len(timestamps)

    def _pad_or_trim(arr, target_len):
        arr = np.asarray(arr)
        if len(arr) == target_len:
            return arr
        if len(arr) > target_len:
            return arr[:target_len]
        return np.pad(arr, (0, target_len - len(arr)), mode='constant', constant_values=np.nan)

    melted_weights_df[f'{kernel_name}_weights'] = melted_weights_df[f'{kernel_name}_weights'].apply(
        _pad_or_trim,
        target_len=expected_plot_bins,
    )

    n_unique_cells = weights_unique[index_cols].drop_duplicates().shape[0]
    n_complete_cells = len(complete_index)
    raw_len = int(melted_weights_df[f'{kernel_name}_weights'].apply(len).mode().iloc[0])
    print(
        f"Prepared '{kernel_name}': plotted length={expected_plot_bins}, "
        f"kept {n_complete_cells}/{n_unique_cells} cells with complete experience coverage."
    )

    if plot:
        if split_by_cell_type:
            if cell_types_to_plot is None:
                cell_types_to_plot = np.sort(melted_weights_df['cell_type'].dropna().unique())
            for cell_type in cell_types_to_plot:
                subset_df = melted_weights_df[melted_weights_df['cell_type'] == cell_type]
                gep.plot_weights_and_coding_score_heatmaps_for_experience_levels_main_figure(
                    kernel_name,
                    subset_df,
                    run_params_tmp,
                    row_condition=row_condition,
                    col_condition=col_condition,
                    vmax=vmax,
                    xlabel=xlabel,
                    suptitle=cell_type,
                    save_dir=None,
                    folder=None,
                )
        else:
            gep.plot_weights_and_coding_score_heatmaps_for_experience_levels_main_figure(
                kernel_name,
                melted_weights_df,
                run_params_tmp,
                row_condition=row_condition,
                col_condition=col_condition,
                vmax=vmax,
                xlabel=xlabel,
                suptitle=suptitle,
                save_dir=None,
                folder=None,
            )

    return reformatted_weights_df, melted_weights_df, run_params_tmp



######## image selectivity & within session changes for clusters ######

def add_image_index_column(df):
    '''
    for a dataframe with image_name as a column, create a new column 'image_index' based on sorted order of image names

    currently only works for dfs with image_names from image sets A and B
    '''
    # make lookup table
    image_names_A = list(df[df.image_set == 'A'].image_name.unique())
    image_indices_A = list(np.argsort(image_names_A))
    image_names_B = list(df[df.image_set == 'B'].image_name.unique())
    image_indices_B = list(np.argsort(image_names_B))

    image_names = image_names_A + image_names_B
    image_indices = image_indices_A + image_indices_B

    image_dict = dict(zip(image_names, image_indices))

    # add image_index column using lookup table
    df['image_index'] = [image_dict[image_name] for image_name in df.image_name.values]

    return df


def get_cell_list_ordered_by_pref_image_index(df):
    '''
    take a dataframe containing mean image responses for cells and return list of cell_specimen_ids
    in order of preferred image and mean response within each preferred image
    df: multi_session_df with 'image_index' and 'mean_response' as columns
    '''
    # remove omissions
    df = df[df.image_name!='omitted']
    image_indices = np.sort(df['image_index'].unique())
    cell_list = []
    for image_index in image_indices:
        # get cells with pref stim for this image index
        tmp = df[(df['image_index'] == image_index) & (df.pref_stim == True)]
        # sort cells by mean response value
        order = np.argsort(tmp.mean_response.values)[::-1]
        # add to list of IDs
        cell_ids = list(tmp.cell_specimen_id.values[order])
        cell_list = cell_list + cell_ids
    return cell_list


def plot_tuning_curve_heatmap_for_cluster(df, cell_list=None, vmax=0.3, cmap='magma', sup_title=None, title=None,
                                          ax=None, save_dir=None, folder=None,
                                          label='response', colorbar=True):
    '''
    plot a heatmap where x axis is image_name and y axis is cell_specimen_ids,
    sorted by the preferred image then mean response within each pref image
    use cell_list for sorting if provided
    '''
    # make sure image_index column exists
    if 'image_index' not in df.columns:
        print('adding image index')
        df = add_image_index_column(df)
    # remove omissions
    # df = df[df.image_name!='omitted']
    image_indices = np.sort(df['image_index'].unique())
    if cell_list is None:
        cell_list = get_cell_list_ordered_by_pref_image_index(df)
    response_matrix = np.empty((len(cell_list), len(image_indices)))
    for i, csid in enumerate(cell_list):
        responses = []
        for image_index in image_indices:
            response = df[(df.cell_specimen_id == csid) & (df['image_index'] == image_index)].mean_response.values[0]
            responses.append(response)
        response_matrix[i, :] = np.asarray(responses)
    if ax is None:
        figsize = (5, 8)
        fig, ax = plt.subplots(figsize=figsize)
        fig.tight_layout()

    ax = sns.heatmap(response_matrix, cmap=cmap, linewidths=0, linecolor='white', square=False,
                     vmin=0, vmax=vmax, robust=True, cbar=colorbar,
                     cbar_kws={"drawedges": False, "shrink": 0.5, "label": label}, ax=ax)

    # import matplotlib.cm
    # cmap = matplotlib.cm.ScalarMappable(norm=None, cmap='magma')
    # cmap.set_clim(vmin=0, vmax=0.2)

    # fig, ax = plt.subplots()
    # cbar = fig.colorbar(cmap, ax=ax)
    # cbar_labels = cbar.ax.get_yticklabels()
    # cbar.ax.set_yticklabels(cbar_labels, fontsize=10)

    ax.set_title(title, va='bottom', ha='center')
    ax.set_xticks(np.arange(0.5, len(image_indices) + 0.5))
    if len(image_indices) > 8:  # if omissions are included
        ax.set_xticklabels(list(image_indices[:8] + 1) + [0], rotation=0, fontsize=14)
    else:
        ax.set_xticklabels(list(image_indices + 1), rotation=0, fontsize=14)
    ax.set_ylabel('cells')
    ax.set_yticks((0, response_matrix.shape[0]))
    ax.set_yticklabels((0, response_matrix.shape[0]), fontsize=14)
    if save_dir:
        plt.suptitle(sup_title, x=0.46, y=0.99, fontsize=18)
        fig.tight_layout()
        plt.gcf().subplots_adjust(top=0.9)
        utils.save_figure(fig, figsize, save_dir, folder, 'tuning_curve_heatmap_' + sup_title + '_' + title)
    return ax


def plot_image_tuning_curves_across_experience_for_cluster(each_image_mdf, cluster_metrics, cluster_id,
                                                           vmax=0.02, cmap='viridis', sort_by_pref_exp_level=True,
                                                           save_dir=None, folder=None):
    '''
    plots heatmap of imaging tuning curves across cells in each cre line in each cluster
    x axis is image index, y axis is cell ID

    if sort_by_pref_exp_level is True, cells are sorted by the max image responses for the preferred experience level for that cluster
    if False, cells are sorted within each experience level

    each_image_mdf is a multi_session_dataframe using conditions = ['cell_specimen_id', 'is_change', 'image_name'], event_type = 'all'
    each_image_mdf must have column 'cluster_id'
    cluster_metrics is obtained using the function processing.get_cluster_metrics()
    '''

    if 'cluster_id' not in cluster_metrics.columns:
        cluster_metrics = cluster_metrics.reset_index()

    figsize = (8, 8)
    fig, ax = plt.subplots(3, 4, figsize=figsize, sharey=False, sharex=False)
    ax = ax.ravel()

    for c, cre_line in enumerate(utils.get_cre_lines()):

        # get image responses for cells in this cluster for a given cre line
        cluster_meta = each_image_mdf[
            (each_image_mdf.cluster_id == cluster_id) & (each_image_mdf.cre_line == cre_line)].copy()
        print(cre_line, len(cluster_meta.cell_specimen_id.unique()))

        if len(cluster_meta) > 0:  # only plot if there are actually cells in this cluster for this cre line
            # get preferred experience level for cluster
            pref_exp_level = \
            cluster_metrics[(cluster_metrics.cluster_id == cluster_id)].dominant_experience_level.values[0]

            if sort_by_pref_exp_level:
                # get order of cells based on tuning in pref experience level
                cell_list = get_cell_list_ordered_by_pref_image_index(cluster_meta[cluster_meta.experience_level == pref_exp_level])
                prefix = 'sort_by_pref_exp_level'
            else:
                cell_list = None
                prefix = 'sort_within_exp_level'

            for i, experience_level in enumerate(utils.get_new_experience_levels()):
                df = cluster_meta[cluster_meta.experience_level == experience_level].copy()
                ax[(c * 4) + i] = plot_tuning_curve_heatmap_for_cluster(df, cell_list=cell_list,
                                                                                 vmax=vmax, cmap='magma',
                                                                                 sup_title=None, title=None,
                                                                                 ax=ax[(c * 4) + i], save_dir=None,
                                                                                 folder=None, label='', colorbar=False)
                ax[(c * 4) + i].set_ylabel('')
                ax[(c * 4) + i].set_yticklabels([])
                if c == 0:
                    ax[(c * 4) + i].set_title(experience_level)
            # ax[0].set_ylabel('cells')
            ax[(c * 4) + 0].set_ylabel(utils.convert_cre_line_to_cell_type(cre_line))
            ax[(c * 4) + 0].set_yticks((0, len(cell_list)))
            ax[(c * 4) + 0].set_yticklabels((0, len(cell_list)), fontsize=14)
            ax[(c * 4) + 3].set_yticklabels([])
            # add custom colorbar on its own axis
            # import matplotlib.cm
            cmap = matplotlib.cm.ScalarMappable(norm=None, cmap='magma')
            cmap.set_clim(vmin=0, vmax=vmax)
            cbar = fig.colorbar(cmap, ax=ax[(c * 4) + 3], label='response')
            # cbar_labels = cbar.ax.get_yticklabels()
            # cbar.ax.set_yticklabels(cbar_labels, fontsize=10)
            # ax[3].axis('off')

            fig.subplots_adjust(wspace=0.3, hspace=0.3)
            fig.suptitle('cluster ' + str(cluster_id), x=0.42, y=0.97)

    if save_dir:
        utils.save_figure(fig, figsize, os.path.join(save_dir, folder), 'tuning_curves',
                          prefix + '_cluster_' + str(cluster_id) + '_tuning_curves')


def plot_single_cell_tuning_curve_across_experience_levels(cell_specimen_id, image_mdf, response_metrics,
                                                           save_dir=None, folder=None):
    '''
    plots mean image response for each experience level for a single cell, sorted by the magnitude of the mean response
    includes lifetime sparseness value in title
    image_mdf: multi_session_df with one row per image per cell_specimen_id, including columns 'mean_response' and 'image_index'
    response_metrics: table of metric values for single cells, obtained using cell_metrics.get_cell_metrics_for_conditions()
    '''
    figsize = (10,2)
    fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True)

    for i, experience_level in enumerate(utils.get_new_experience_levels()):
        cdf = image_mdf[(image_mdf.cell_specimen_id==cell_specimen_id)&(image_mdf.experience_level==experience_level)]

        tmp = cdf[cdf.image_name!='omitted'].sort_values(by='mean_response', ascending=False)
        image_ids = list(tmp.image_index.values+1)
        tuning_curve = list(tmp.mean_response.values) + [cdf[cdf.image_name=='omitted'].mean_response.values]
        sparseness = response_metrics[(response_metrics.cell_specimen_id==cell_specimen_id) &
                                    (response_metrics.experience_level==experience_level)].lifetime_sparseness.values[0]
        sparseness = np.round(sparseness, 2)

        ax[i].plot(tuning_curve)
        ax[i].set_ylabel('')
        ax[i].set_xticks(np.arange(0, len(image_ids)+1))
        ax[i].set_xticklabels(image_ids+[0]);
        ax[i].set_xlabel('Sorted image index')
        ax[i].set_title(experience_level+'\nsparseness: '+str(sparseness))
    ax[0].set_ylabel('Response')

    cluster_id = cdf.cluster_id.unique()[0]
    cre_line = cdf.cre_line.unique()[0]
    title = 'Cluster '+str(cluster_id)+' - '+utils.convert_cre_line_to_cell_type(cre_line)+', csid: '+str(cell_specimen_id)
    plt.suptitle(title, x=0.5, y=1.35, fontsize=18)

    fig.subplots_adjust(wspace=0.4)

    if save_dir:
        filename = utils.convert_cre_line_to_cell_type(cre_line)+'_'+'cluster_'+str(cluster_id)+'_csid_'+str(cell_specimen_id)
        utils.save_figure(fig, figsize, os.path.join(save_dir, folder, 'tuning_curves'), 'single_cell_plots', filename)
        plt.close()



def plot_significance_grid(df, rm_features=None, cre_lines=None, save_dir=None):
    '''
    Plot significance grid for each feature and CRE line.

    Args:
    - df (pd.DataFrame): DataFrame containing significance data.
    - rm_features (list): List of features to analyze.
    - cre_lines (list): List of CRE lines.
    - save_dir (str): Directory to save the plots.

    Returns:
    - None
    '''
    exp_colors = gvt.project_colors()

    if rm_features is None:
        rm_features = df['metric'].unique()
    if cre_lines is None:
        cre_lines = df['CRE'].unique()

    for rm_f in rm_features:
        for cre in cre_lines:
            # Set up the grid plot
            figsize = (10, 10)
            fig, ax = plt.subplots(figsize=figsize)

            comparison = np.unique([df[(df['CRE']==cre)]['pair1'].unique(), df[(df['CRE']==cre)]['pair2'].unique()])
            comparison = sorted(comparison, key=processing.custom_sort)
            xticklabels = []
            for pair1 in comparison:
                xticklabels.append(pair1)
                yticklabels = []
                for pair2 in comparison:
                    exp_level = pair2.split(' ')[-1]
                    yticklabels.append(pair2)
                    subset = df[(df['metric']==rm_f) & (df['pair1']==pair1) & (df['pair2']==pair2) & (df['CRE']==cre)]
                    
                    # Plot the point with significance indicator
                    if not subset.empty:
                        marker = '*' if subset['significance'].values[0] else ''
                        ax.scatter(subset['pair1'], subset['pair2'], marker=marker, color=exp_colors[exp_level], linewidths=6, label=f'{pair1}')
                    
            # Customize the plot
            ax.grid(alpha=0.3)
            ax.set_xticklabels(xticklabels, rotation=90)
            plt.gca().invert_yaxis()
            ax.legend('')
            ax.set_xlabel('Cluster ID and exp level')
            ax.set_ylabel('Cluster ID and exp level')
            ax.set_title(f'Significance Level Grid Plot {cre} {rm_f}')
            plt.tight_layout()
            plt.show()
            if save_dir:
                filename = f'{rm_f}_{cre}_significance_grid'
                utils.save_figure(fig, figsize, save_dir, folder, filename, formats=['.png', '.pdf'])
                plt.close()
            # Save the plot
            folder = 'cluster_comparisons_pref_image'
            if save_dir and utils.should_save_output(folder):
                filename = f'{rm_f}_{cre}_significance_table_with_color.pdf'
                figname = os.path.join(save_dir, folder, filename)
                fig.savefig(figname)

                filename = f'{rm_f}_{cre}_significance_table_with_color.png'
                figname = os.path.join(save_dir, folder, filename)
                fig.savefig(figname)
            plt.close()



def plot_kde_rugplot(ax, data, color, y_shift, linestyle='-'):
    '''
    Plot kernel density estimate and rug plot.

    Args:
    - ax (matplotlib.axes.Axes): Axes object for plotting
    - data (np.ndarray): Data to plot.
    - color (str): Color for the plot.
    - y_shift (float): Shift value for the plot.
    - linestyle (str): Linestyle for the plot.

    Returns:
    - matplotlib.axes.Axes: Axes object with the plot.
    '''
    ax = sns.kdeplot(np.squeeze(data), color=color, linewidth=3, linestyle=linestyle, ax=ax)
    ax.plot(data, [y_shift]*len(data), '|', color=color)
    ax.set_yscale('linear')
    return ax

def plot_response_boxplot(ax, data, colors, patch_artist=True, widths=0.5):
    '''
    Plot boxplot for response data.

    Args:
    - ax (matplotlib.axes.Axes): Axes object for plotting
    - data (list): List of data arrays.
    - colors (list): List of colors for the plot.
    - patch_artist (bool): Whether to use patch artist for boxplot.
    - widths (float): Width of the boxplot.

    Returns:
    - matplotlib.axes.Axes: Axes object with the plot.
    '''
    if ax is None:
        fig, ax = plt.subplots(1, 1)
    
    data_without_nans = []
    for d in data:
        if len(d) != 0:
            nan_mask = np.isnan(d)
            data_without_nans.append(d[~nan_mask])

    bplot = ax.boxplot(np.squeeze(data_without_nans).T, patch_artist=patch_artist, widths=widths)

    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)

    ax.set_yscale('log')
    plt.tight_layout()
    return ax

def plot_cluster_rugplots(cluster_meta, rm_unstacked, ax, cre_line, cluster_ids, exp_levels, rm_f, linestyles=None, test='MW', colors=[]):
    '''
    Plot cluster rug plots.

    Args:
    - cluster_meta (pd.DataFrame): DataFrame containing cluster id data.
    - rm_unstacked (pd.DataFrame): DataFrame containing unstacked response metric data.
    - ax (matplotlib.axes.Axes): Axes object for plotting
    - cre_line (str): CRE line.
    - cluster_ids (list): List of cluster IDs.
    - exp_levels (list): List of experience levels.
    - rm_f (str): Feature to analyze.
    - linestyles (list): List of linestyles for the plot.
    - test (str): Statistical test to use.
    - colors (list): List of colors for the plot.

    Returns:
    - matplotlib.axes.Axes: Axes object with the plot.
    - dict: Dictionary containing the plotted data.
    '''
    custom_lines = []
    labels = []
    all_data = []
    all_colors = []
    colors = gvt.project_colors()
    
    y_shift_base = -0.01
    xmin, xmax = [0, 0]
    start = True
    # fontsize = 16
    if linestyles is None:
        linestyles = ['-']*len(cluster_ids)

    pattern = re.compile(r'response')
    for cluster_id, exp_level, linestyle in zip(cluster_ids, exp_levels, linestyles):
        data = processing.prepare_data(cluster_meta, rm_unstacked, cluster_id=cluster_id, exp_level=exp_level, cre_line=cre_line, rm_f=rm_f)

        if len(data) > 1:
            match = pattern.search(rm_f)
            if match:
                all_data.append(data)
                all_colors.append(colors[exp_level])
            else:
                ax = plot_kde_rugplot(ax, data, colors[exp_level], y_shift_base, linestyle)
            if start:
                y_shift = ax.get_ylim()[0]
                start = False
            y_shift_base += y_shift

            if not match:
                xmin = min(min(data), xmin)
                xmax = max(max(data), xmax)
                ax.set_xlim([xmin, xmax * 1.2])

            custom_lines.append(Line2D([0], [0], color=colors[exp_level], linestyle=linestyle, lw=4))
            labels.append(f'Clust {cluster_id} {processing.get_experience_map(exp_level)}')
    return ax, data


# plot the distribution of correlation values comparing each cell to each cluster, separated by whether the comparison is within or across clusters
def plot_within_across_cluster_correlations(correlations_summary, save_dir=None, folder=None):
    """
    Plots the within and across cluster correlations, and the difference between them, for each cluster ID

    correlations_summary: dataframe containing one row for each cell_specimen_id, with columns for the cluster_id the cell belongs to, 
    the value of the correlation of that cell's coding scores with its cluster average, the average of the correlation of that cells coding score with every other cluster,
    and the ratio and difference of within vs across cluster correlations
    """
    n_clusters=12
    paired = sns.color_palette("Paired")
    figsize = (8,5)
    fig, ax = plt.subplots(figsize=figsize)
    order = [int(cluster_id) for cluster_id in np.sort(correlations_summary.cluster_id.unique())]
    ax = sns.pointplot(data=correlations_summary, x='cluster_id', y='within_cluster_correlation', order=order, color=paired[1], label='within cluster correlation', ax=ax)
    ax = sns.pointplot(data=correlations_summary, x='cluster_id', y='across_cluster_correlation', order=order, color=paired[3], label='across cluster correlation', ax=ax)
    #ax = sns.pointplot(data=correlations_summary, x='cluster_id', y='correlation_diff', order=order, color=paired[5], label='difference', ax=ax)
    ax.legend(fontsize='small', bbox_to_anchor=(1,1))
    ax.set_title('within vs across cluster correlation')
    ax.set_ylabel('correlation')
    ax.set_xlabel('cluster ID')
    ax.set_ylim(-0.2, 1.1)

    if save_dir: 
        utils.save_figure(fig, figsize, save_dir, folder, 'within_across_cluster_correlation_'+str(n_clusters))


def plot_response_metrics_boxplot(response_metrics, metric=None, ylabel=None, plot_by_experience=True,
                                  color='gray', orient='v', save_dir=None, folder=None, ax=None):
    """
    Plot metric distributions for all clusters split by experience level, if experience level is provided,
    otherwise plot across experience levels

    Parameters:
    - response_metrics (DataFrame): DataFrame containing response metrics
    - plot_by_experience (Bool): If True, split and color boxplots by experience level
    """

    if plot_by_experience:
        experience_level_colors = utils.get_experience_level_colors()
        experience_levels = utils.get_new_experience_levels()
        suffix = '_by_experience'
    else:
        suffix = ''

    if ylabel is None:
        ylabel = metric

    n_clusters = len(response_metrics.cluster_id.unique())

    order = np.arange(0, n_clusters + 1, 1)
    if ax is None:
        figsize = (10, 3)
        fig, ax = plt.subplots(figsize=figsize)

    data = response_metrics.copy()
    if plot_by_experience is True:
        if orient == 'h':
            ax = sns.boxplot(data=data, y='cluster_id', x=metric, showfliers=False, orient='h',
                                hue='experience_level', hue_order=experience_levels, palette=experience_level_colors,
                                width=0.5, boxprops=dict(alpha=.7), ax=ax)
        else:
            ax = sns.boxplot(data=data, x='cluster_id', y=metric, order=order, showfliers=False,
                             hue='experience_level', hue_order=experience_levels, palette=experience_level_colors,
                             width=0.5, boxprops=dict(alpha=.7), ax=ax)
        ax.get_legend().remove()
    else:
        if orient == 'h':
            ax = sns.boxplot(data=data, y='cluster_id', x=metric, showfliers=False, orient='h',
                        color=color, width=0.5, boxprops=dict(alpha=.7), ax=ax)
        else:
            ax = sns.boxplot(data=data, x='cluster_id', y=metric, order=order, showfliers=False,
                             color=color, width=0.5, boxprops=dict(alpha=.7), ax=ax)
    ax.set_title(ylabel)
    ax.set_xlabel('')
    ax.set_ylabel('')
    # ax.set_xticks(order + 1)
    # ax.set_xlim((0.5, n_clusters + 0.5))
    ax.spines[['right', 'top']].set_visible(False)

    if orient == 'h':
        ax.set_ylabel('cluster ID')
        ax.set_xlabel(ylabel)
    else:
        ax.set_xlabel('cluster ID')
        ax.set_ylabel(ylabel)
    # ax.legend(loc='upper right', fontsize='xx-small', title_fontsize='xx-small')

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, folder, metric+'_all_clusters'+suffix)

    return ax


def experience_stats_fdr(groups, metric, alpha=0.05, group_column='mouse_id', event_type='Not specified'):
    """
    Test for a difference across experience levels (F/N/N+) within each group, treating all
    groups as ONE family with Benjamini-Hochberg FDR correction across groups.

    Each group is tested with the same machinery as ppf.add_stats_to_plot_for_hues
    (compute_stats: MLM with random intercept for group_column, ANOVA fallback, Holm-corrected
    pairwise). A group is significant if its BH-corrected overall p < alpha AND at least one
    pairwise comparison is significant (same pairwise rule as add_stats_to_plot_for_hues).

    groups: list of (data, cell_type, metadata_dict), one per group (e.g. cluster or cluster x feature).
    Returns (sig: list of bool aligned with groups, stats_table with added columns
    'omnibus_pvalue_fdr_bh' and 'significant_fdr_bh').
    """
    from statsmodels.stats.multitest import multipletests
    from visual_behavior.visualization.ophys import platform_paper_figures as ppf

    jobs, idx = [], []
    for i, (data, cell_type, metadata) in enumerate(groups):
        if data['experience_level'].nunique() < 2:
            continue
        jobs.append(dict(subset=data, metric=metric, column_to_compare='experience_level',
                         use_mlm=ppf.USE_MLM, group_column=group_column, event_type=event_type,
                         cell_type=cell_type, metadata=metadata))
        idx.append(i)
    results = ppf._run_panel_stats_jobs(jobs)

    sig = [False] * len(groups)
    tables = []
    if results:
        p = np.array([r[0] for r in results], dtype=float)
        p_bh = np.full_like(p, np.nan)
        ok = np.isfinite(p)
        if ok.any():
            p_bh[ok] = multipletests(p[ok], method='fdr_bh')[1]
        for i, (_, panel_stats), pb in zip(idx, results, p_bh):
            n_levels = groups[i][0]['experience_level'].nunique()
            pair_sig = False
            if not panel_stats.empty:
                if n_levels > 2 and 'reject' in panel_stats.columns:
                    pair_sig = bool(panel_stats['reject'].any())
                elif n_levels == 2 and 'one_way_anova_p_val' in panel_stats.columns:
                    pair_sig = bool((panel_stats['one_way_anova_p_val'] < alpha).any())
            sig[i] = bool(np.isfinite(pb) and pb < alpha and pair_sig)
            panel_stats = panel_stats.copy()
            panel_stats['omnibus_pvalue_fdr_bh'] = pb
            panel_stats['significant_fdr_bh'] = sig[i]
            tables.append(panel_stats)
    stats_table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return sig, stats_table


def plot_response_metrics_boxplot_by_cre(response_metrics, metric=None, cluster_meta=None, min_cluster_fraction=0.04,
                                        ylabel=None, line_val=None, match_clusters=True, ylims=None,
                                        horiz=False, pointplot=False, save_dir=None, stats_dir=None, suffix='', ax=None,
                                        show_stats=False, notch=False, box_alpha=0.7):
    """
    Plot running modulation for different cell types and experience levels.
    
    Parameters:
    - response_metrics (DataFrame): DataFrame containing response metrics
    - show_stats (bool): if True, test for differences across experience levels within each
      cluster (per cell type) via experience_stats_fdr (MLM, mouse random intercept; ANOVA fallback;
      Holm-corrected pairwise; Benjamini-Hochberg FDR across all clusters x cell types for this
      metric) and draw one asterisk above a cluster's boxes when significant.
    - notch, box_alpha: boxplot style (defaults unchanged; S21 uses notch=True, box_alpha=0.75 to match S20) The stats table is saved to stats_dir / save_dir. Default False (unchanged).
    """
    experience_level_colors = utils.get_experience_level_colors()
    experience_levels = utils.get_new_experience_levels()
    cre_lines = utils.get_cre_lines()

    if ylabel is None:
        ylabel = metric

    cluster_colors_dict = get_cluster_colors_dict()

    own_fig = ax is None

    order = np.sort(response_metrics.cluster_id.unique())
    n_clusters = len(order)

    _plotted = []   # collect the per-cre data actually plotted, for descriptive-value saving
    _orders = []    # x order (cluster ids) per cre, for placing stats stars

    # if match_clusters is False, set axis widths to be proportional to the number of clusters per cre
    cre_widths = []
    if cluster_meta is not None and min_cluster_fraction is not None:
        for i, cre_line in enumerate(cre_lines):
            sub = cluster_meta[cluster_meta.cre_line == cre_line]
            cluster_totals = sub.cluster_id.value_counts()
            keep = cluster_totals[cluster_totals / cluster_totals.sum() >= min_cluster_fraction].index
            cre_widths.append(len(keep)*0.5)    

    if ax is None:
        if horiz:
            if not match_clusters:
                figsize = (12, 2.5)
                fig, ax = plt.subplots(1, len(cre_lines), figsize=figsize, sharey=True, sharex=match_clusters, gridspec_kw={'width_ratios': cre_widths})
                suffix = suffix+'_matched'
            else:
                figsize = (20, 2.5)
                fig, ax = plt.subplots(1, len(cre_lines), figsize=figsize, sharey=True, sharex=match_clusters)
            suffix = suffix + '_horiz'
        else:
            figsize = (10, 9)
            fig, ax = plt.subplots(len(cre_lines), 1, figsize=figsize, sharey=True, sharex=True)
            suffix = suffix + '_vert'
    
    for i, cre_line in enumerate(cre_lines):
        data = response_metrics[response_metrics.cre_line==cre_line]

        # if cluster_meta is provided, limit data to clusters over a size threshold
        if cluster_meta is not None and min_cluster_fraction is not None:
            sub = cluster_meta[cluster_meta.cre_line == cre_line]
            cluster_totals = sub.cluster_id.value_counts()
            keep = cluster_totals[cluster_totals / cluster_totals.sum() >= min_cluster_fraction].index
            if cre_line == 'Slc17a7-IRES2-Cre':
                keep = keep.append(pd.Index([12]))
            data = data[data.cluster_id.isin(keep)]

        _plotted.append(data)
        _orders.append(order if match_clusters else np.sort(data.cluster_id.unique()))

        if match_clusters == False:
            order = np.sort(data.cluster_id.unique())

        if pointplot:
            ax[i] = sns.pointplot(data=data, x='cluster_id', y=metric, order=order,
                                hue='experience_level', hue_order=experience_levels, palette=experience_level_colors,
                                join=False, dodge=0.3, ax=ax[i])
            ax[i].axhline(y=0, xmin=0, xmax=1, linestyle='--', color='gray')
        else:
            ax[i] = sns.boxplot(data=data, x='cluster_id', y=metric, order=order, showfliers=False,
                               hue='experience_level', hue_order=experience_levels, palette=experience_level_colors,
                               width=0.6, notch=notch, boxprops=dict(alpha=box_alpha), ax=ax[i])

        colors = [cluster_colors_dict[k] for k in order]
        ax[i].set_xticklabels(order)
        for tick, color in zip(ax[i].get_xticklabels(), colors):
            tick.set_color(color)

        ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line))
        ax[i].get_legend().remove()
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        # ax[i].set_xticks(order+1)
        # ax[i].set_xlim((0.5, n_clusters+0.5))
        ax[i].spines[['right', 'top']].set_visible(False)
        if line_val is not None:
            ax[i].axhline(y=line_val, xmin=0, xmax=1, color='gray', linestyle='--', linewidth=1)
        if ylims is not None:
            ax[i].set_ylim(ylims)

    # experience-level stats per cluster: one star above a cluster's boxes if significant.
    # All cluster x cell-type tests for this metric form one family -> Benjamini-Hochberg FDR
    # on the overall (omnibus) p. Drawn after all panels so shared-y panels use the same top.
    stats_table = pd.DataFrame()
    if show_stats and horiz and not pointplot:
        groups, where = [], []
        for j, (cre_line, data, cre_order) in enumerate(zip(cre_lines, _plotted, _orders)):
            if 'mouse_id' not in data.columns and cluster_meta is not None and 'mouse_id' in cluster_meta.columns:
                data = data.copy()
                data['mouse_id'] = data['cell_specimen_id'].map(cluster_meta['mouse_id'])
            cell_type = utils.convert_cre_line_to_cell_type(cre_line)
            for loc, cid in enumerate(cre_order):
                groups.append((data[data.cluster_id == cid], cell_type, dict(condition='cluster_id', data_subset=cid)))
                where.append((j, loc))
        sig, stats_table = experience_stats_fdr(groups, metric)
        ytop = ylims[1] if ylims is not None else max(a.get_ylim()[1] for a in np.atleast_1d(ax))
        ylo = ax[0].get_ylim()[0]
        rng = ytop - min(ylo, 0.0) if ytop - min(ylo, 0.0) > 0 else 1.0
        for (j, loc), is_sig in zip(where, sig):
            if is_sig:
                ax[j].text(loc, ytop + 0.03 * rng, '*', fontsize=15, ha='center', va='bottom', color='k')
        for a in np.atleast_1d(ax):
            a.set_ylim(top=ytop + 0.10 * rng)
        from visual_behavior.visualization.ophys import platform_paper_figures as ppf
        ppf._fit_stat_stars_within_axes(ax)

    ax[i].set_xlabel('Cluster ID')
    if horiz:
        ax[0].set_ylabel(ylabel)
        for i in range(3):
            ax[i].set_xlabel('Cluster ID')
        if own_fig:
            plt.subplots_adjust(wspace=0.05)
    else:
        ax[1].set_ylabel(ylabel)
        if own_fig:
            plt.subplots_adjust(hspace=0.5, wspace=0.05)
    # ax[1].legend(loc='upper right', fontsize='xx-small', title_fontsize='xx-small')
    # plt.suptitle(metric.replace("_", " "), x=0.51, y=0.95)


    if save_dir and own_fig:
        utils.save_figure(fig, figsize, save_dir, 'response_metrics', metric+suffix)

    # this panel runs no significance test -- save the descriptive metric values
    # (per cre line / cluster / experience level) so composites can capture them.
    # stats_dir (composite embedding) writes there directly; else fall back to save_dir.
    _stats_out = stats_dir if stats_dir is not None else (
        os.path.join(save_dir, 'response_metrics') if save_dir is not None else None)
    if _stats_out is not None and not utils.should_save_output(_stats_out):
        _stats_out = None
    if _stats_out is not None and len(_plotted) > 0:
        if not os.path.exists(_stats_out):
            os.makedirs(_stats_out)
        values = pd.concat(_plotted, ignore_index=True)
        values = (values.groupby(['cre_line', 'cluster_id', 'experience_level'])[metric]
                  .describe().reset_index())
        values.to_csv(os.path.join(_stats_out, metric + suffix + '_values.csv'), index=False)
    if _stats_out is not None and len(stats_table):
        from visual_behavior.visualization.ophys import platform_paper_figures as ppf
        stats_table.to_csv(os.path.join(_stats_out, metric + suffix + '_by_cluster'
                                        + ppf._stats_suffix_for_table(stats_table)), index=False)

    return ax


def plot_response_metrics_boxplot_by_cre_as_cols(response_metrics, metric=None, label=None, lims=None,
                                                 horiz=False, line_val=None, save_dir=None, folder=None, suffix=''):
    """
    Plot running modulation for different cell types and experience levels.

    Parameters:
    - response_metrics (DataFrame): DataFrame containing response metrics

    """

    experience_level_colors = utils.get_experience_level_colors()
    experience_levels = utils.get_new_experience_levels()
    cre_lines = utils.get_cre_lines()

    if label is None:
        label = metric

    order = np.sort(response_metrics.cluster_id.unique())
    n_clusters = len(order)

    if horiz:
        figsize = (8, 8)
        fig, ax = plt.subplots(3, 1, figsize=figsize, sharey=True, sharex=True)
    else:
        figsize = (8, 6)
        fig, ax = plt.subplots(1, 3, figsize=figsize, sharey=True, sharex=True)

    for i, cre_line in enumerate(cre_lines):
        data = response_metrics[response_metrics.cre_line == cre_line]

        if horiz:
            ax[i] = sns.boxplot(data=data, x='cluster_id', y=metric, order=order, showfliers=False,
                                hue='experience_level', hue_order=experience_levels,
                                palette=experience_level_colors,
                                width=0.6, boxprops=dict(alpha=.7), ax=ax[i])
        else:
            ax[i] = sns.boxplot(data=data, y='cluster_id', x=metric, order=order, showfliers=False, orient='h',
                                hue='experience_level', hue_order=experience_levels,
                                palette=experience_level_colors,
                                width=0.6, boxprops=dict(alpha=.7), ax=ax[i])

        ax[i].set_title(utils.convert_cre_line_to_cell_type(cre_line))
        ax[i].get_legend().remove()
        ax[i].set_xlabel('')
        ax[i].set_ylabel('')
        # ax[i].set_xticks(order+1)
        # ax[i].set_xlim((0.5, n_clusters+0.5))
        ax[i].spines[['right', 'top']].set_visible(False)
        if line_val is not None:
            if horiz:
                ax[i].axhline(y=line_val, xmin=0, xmax=1, color='gray', linestyle='--', linewidth=1)
            else:
                ax[i].axvline(x=line_val, ymin=0, ymax=1, linestyle='--', color='gray', linewidth=1)
    if horiz:
        ax[1].set_ylabel(label)
        ax[2].set_xlabel('Cluster ID')
        if lims:
            for i in range(3):
                ax[i].set_ylim(lims)
    else:
        ax[0].set_ylabel('Cluster ID')
        ax[1].set_xlabel(label)
        if lims:
            for i in range(3):
                ax[i].set_xlim(lims)

    # ax[1].legend(loc='upper right', fontsize='xx-small', title_fontsize='xx-small')
    # plt.suptitle(metric.replace("_", " "), x=0.51, y=0.95)
    plt.subplots_adjust(hspace=0.3, wspace=0.3)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, 'response_metrics', metric + suffix)

    return ax


def plot_metric_feature_coding_relationship(metric_data, x, y, xlabel=None, ylabel=None, title=None, color_by_cre=True, xlims=(-0.1, 1.1), ylims=(-0.1, 1.1), ax=None, save_dir=None):
    import scipy

    cell_type_colors = utils.get_cell_type_colors()
    cre_lines = np.sort(metric_data.cre_line.unique())

    if xlabel is None:
        xlabel = x
    if ylabel is None:
        ylabel = y

    if ax is None:
        figsize = (3, 3)
        fig, ax = plt.subplots(figsize=figsize)
    # only include cells that code for this feature
    data = metric_data[metric_data[x] > 0]
    if color_by_cre:
        for i, cre_line in enumerate(cre_lines):
            ax = sns.kdeplot(data=data[data.cre_line == cre_line], x=x, y=y, label=utils.get_abbreviated_cell_type(cre_line), color=cell_type_colors[i], fill=False, levels=10, thresh=.2, cut=0, ax=ax)
        ax.legend(loc='upper left', fontsize='small')
        title = 'cre_colors'
    else:
        corr_data = data[[x, y, 'cre_line', 'cell_specimen_id']]
        corr_data = corr_data.dropna()
        r, p = scipy.stats.pearsonr(corr_data[x].values, corr_data[y].values)
        legend = 'r = ' + str(np.round(r, 2)) + ', p = ' + str(np.round(p, 4)) + '\nn = ' + str(len(corr_data.cell_specimen_id.unique())) + ' cells'
        ax = sns.kdeplot(data=data, x=x, y=y, color='gray', levels=15, thresh=.2, cut=0, fill=False, label=legend, ax=ax)

    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)

    if xlims is not None:
        ax.set_xlim(xlims)
    if ylims is not None:
        ax.set_ylim(ylims)

    # plot correlation value
    if xlims and ylims:
        x_loc = xlims[0] + (xlims[1] * 0.1)
        y_loc = ylims[1] - (ylims[1] * 0.15)
    else:
        x_loc = ax.get_xlim()[0] + (ax.get_xlim()[0] * 0.02)
        y_loc = ax.get_ylim()[1] - (ax.get_ylim()[1] * 0.15)
    ax.text(s=legend, x=x_loc, y=y_loc, fontsize=14)
    # ax.legend()
    ax.set_title(title)

    if save_dir:
        utils.save_figure(fig, figsize, save_dir, 'metric_feature_coding_correlations', x + '_' + y + '_' + title)

    return ax


def plot_cluster_heatmaps_with_SSE_matrix(original_cluster_means, shuffled_cluster_means, SSE_matrix_sorted, session_colors=True, experience_index=None, save_dir=None, folder=None):
    """
    Plot cluster heatmaps with original and shuffled clusters, and a heatmap of mean SSE values.

    Args:
    - cluster_means: DataFrame containing original cluster means
    - shuffled_cluster_means: DataFrame containing shuffled cluster means
    - shuffled_clusters_dict: Dictionary containing shuffled clusters
    - processing: Object with processing methods
    - session_colors: If True, use session colors for heatmap coloring
    - experience_index: Index for experience level coloring
    - save_dir: Directory to save the figure
    - folder: Folder name for saving the figure

    Returns:
    - fig: Figure object
    """
    import matplotlib.gridspec as gr
    cluster_ids = original_cluster_means.index.values
    n_clusters = len(cluster_ids)
    majorlabels_fontsize=18
    annot_fontsize=14

    if session_colors:
        assert experience_index is None, 'Use only one of session_colors or experience_index'
    
    if session_colors:
        cluster_means_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(original_cluster_means)
        shuffled_cluster_means_remapped, coding_score_cmap, vmax = remap_coding_scores_to_session_colors(shuffled_cluster_means)
    else:
        cluster_means_remapped = original_cluster_means.copy()
        shuffled_cluster_means_remapped = shuffled_cluster_means.copy()
        coding_score_cmap = utils.get_experience_level_cmap()[experience_index]
        vmax = 1
    cluster_means_remapped = cluster_means_remapped.T.copy()
    shuffled_cluster_means_remapped = shuffled_cluster_means_remapped.T.copy()

    gs = gr.GridSpec(n_clusters+1, n_clusters+1, width_ratios=[2]*(n_clusters+1), height_ratios=[2]*(n_clusters+1))

    figsize = (10, 10)
    fig = plt.figure(figsize=figsize)
    if 'all-images' in shuffled_cluster_means_remapped.columns:
        features = processing.get_features_for_clustering()
    else: 
        features = processing.get_feature_labels_for_clustering()

    # plot original clusters
    for i, cluster_id in enumerate(cluster_ids):
        ax = fig.add_subplot(gs[0, i])
        ax = sns.heatmap(cluster_means_remapped[cluster_id].unstack().loc[features],
                        xticklabels=['F', 'N', 'N+'], yticklabels=features, # yticklabels=['I', 'O', 'T', 'B'],
                        cmap=coding_score_cmap, vmin=0, vmax=vmax, cbar=False, ax=ax)
        if i != 0:
            ax.set_yticklabels('')
        else:
            # ax.set_ylabel('Features', fontsize=annot_fontsize)
            ax.set_yticklabels(ax.get_ymajorticklabels(), fontsize=annot_fontsize-5)
        ax.set_xticklabels('')
        ax.set_xlabel('')
        ax.set_title(str(cluster_id), fontsize=annot_fontsize)
        sns.despine(ax=ax, top=False, bottom=False, right=False, left=False)
        ax.tick_params(which='both', bottom=False, top=False, right=False, left=False)

    # plot shuffled clusters
    for i, cluster_id in enumerate(cluster_ids):
        ax = fig.add_subplot(gs[cluster_id, n_clusters])
        ax = sns.heatmap(shuffled_cluster_means_remapped[cluster_id].unstack().loc[features],
                        xticklabels=['F', 'N', 'N+'], yticklabels=['I', 'O', 'T', 'B'],
                        cmap=coding_score_cmap, vmin=0, vmax=vmax, cbar=False, ax=ax)
        ax.set_yticklabels('')
        ax.set_xlabel('')
        ax.set_ylabel('')
        # ax2 = ax.twiny()
        # ax2.set_ylabel(str(cluster_id))
        # ax2.tick_params(which='both', bottom=False, top=False, right=False, left=False)
        ax.text(s=str(cluster_id), x=3.5, y=2.5, fontsize=annot_fontsize, rotation=0)
        if cluster_id != n_clusters:
            ax.set_xticklabels('')
        else:
            # ax.set_xlabel('Exp. level', fontsize=annot_fontsize)
            ax.set_xticklabels(ax.get_xmajorticklabels(), fontsize=annot_fontsize-2, rotation=0)
            utils.color_xaxis_labels_by_experience(ax)
        sns.despine(ax=ax, top=False, bottom=False, right=False, left=False)
        ax.tick_params(which='both', bottom=False, top=False, right=False, left=False)

    # Plot SSE
    SSE_mean = SSE_matrix_sorted.drop(columns=['n_boot']).groupby('cluster_id').mean()
    labels = np.arange(1, len(SSE_mean)+1)
    ax = fig.add_subplot(gs[1:, :n_clusters])
    ax = sns.heatmap(SSE_mean, annot=True, cmap='Greys_r', annot_kws={"size": annot_fontsize},
                    yticklabels=labels, xticklabels=labels, cbar=False, ax=ax)

    ax.set_yticklabels(ax.get_ymajorticklabels(), fontsize=majorlabels_fontsize, rotation=0)
    ax.set_ylabel(f'Shuffled clusters', fontsize=majorlabels_fontsize)
    ax.set_xticklabels(ax.get_xmajorticklabels(), fontsize=majorlabels_fontsize)
    ax.set_xlabel('Original clusters', fontsize=majorlabels_fontsize)

    # plt.tight_layout()
    if save_dir:
        fig_title = f'mean_SSE_heatmap_all_cells'
        utils.save_figure(fig, figsize=figsize, save_dir=save_dir, folder=folder,
                    fig_title=fig_title, formats=['.png'])

    return fig


    ########## Main cluster properties ################



def plot_cluster_kernel_overlays_summary(
    weights_df,
    run_params,
    cluster_kernel_pairs=None,
    linewidth=1.4,
    share_y_across=True,
    x_sb_seconds=0.5,
):
    """
    Summary grid: rows = cell types, columns = selected (cluster, kernel) pairs
    per cell type. Each panel overlays mean kernel weights across experience
    levels for that cluster x kernel.

    cluster_kernel_pairs: dict mapping cell_type -> (clusters, kernels) lists
        of equal length. Default uses Exc/Sst/Vip rows with the canonical
        clusters and kernels.

    share_y_across:
        True  - share y across each row (y scalebar only on leftmost panel)
        False - each panel autonomous (y scalebar on every panel)

    Omissions panels are clipped to the first 1.5 seconds; all other kernels
    use their full range. X scalebar length is x_sb_seconds (uniform across
    all panels), labeled only on the bottom row.
    """
    if cluster_kernel_pairs is None:
        cluster_kernel_pairs = {
            "Excitatory":     ([2, 4, 3, 11, 12], ["all-images", "all-images", "all-images", "hits", "pupil"]),
            "Sst Inhibitory": ([6, 4, 3, 10, 12], ["all-images", "all-images", "all-images", "hits", "pupil"]),
            "Vip Inhibitory": ([2, 8, 9, 11, 12], ["all-images", "omissions",  "omissions",  "hits", "pupil"]),
        }

    cell_types = list(cluster_kernel_pairs.keys())
    n_rows = len(cell_types)
    n_cols = max(len(pairs[0]) for pairs in cluster_kernel_pairs.values())

    df = weights_df.copy()
    df = df[df["cluster_id"].notna() & df["experience_level"].notna() & df["cell_type"].notna()]
    total_per_ct = df.groupby("cell_type")["cluster_id"].size().to_dict()

    g_exp = globals().get("experience_levels")
    available = df["experience_level"].unique()
    ordered_exp = (
        [l for l in g_exp if l in available]
        if g_exp is not None
        else sorted(df["experience_level"].dropna().unique())
    )

    exp_colors = utils.get_experience_level_colors()
    color_map = {lvl: exp_colors[i % len(exp_colors)] for i, lvl in enumerate(ordered_exp)}

    def _kernel_timestamps(name):
        key = "image0" if name == "all-images" else name
        if key not in run_params["kernels"]:
            return None
        kp = run_params["kernels"][key]
        ts = np.round(np.arange(kp["offset"], kp["offset"] + kp["length"], 1 / 31.0), 2)
        return ts[:-1] if "image" in name else ts

    def _pad_or_trim(arr, n):
        a = np.asarray(arr)
        return a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)), constant_values=np.nan)

    def _interval_sec(ts):
        m = np.max(ts)
        return 0.2 if m < 0.7 else (0.5 if m < 1 else 1)

    fig_w = n_cols * 1.4
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(fig_w, n_rows*1.3),
        sharex=False,
        sharey="row" if share_y_across else False,
        squeeze=False,
    )

    for r, cell_type in enumerate(cell_types):
        clusters_list, kernels_list = cluster_kernel_pairs[cell_type]
        for c in range(n_cols):
            ax = axes[r, c]
            if c >= len(clusters_list):
                ax.axis("off")
                continue
            cluster_id = clusters_list[c]
            kernel_name = kernels_list[c]

            ct_df = df[(df["cell_type"] == cell_type) & (df["cluster_id"] == cluster_id)]
            weight_col = f"{kernel_name}_weights"
            timestamps = _kernel_timestamps(kernel_name)
            if (len(ct_df) == 0 or weight_col not in ct_df.columns
                    or timestamps is None or len(timestamps) == 0):
                ax.axis("off")
                continue

            target_len = len(timestamps)
            xlim_max = 2.25 if kernel_name in ("omissions", "hits") else float(timestamps[-1])
            xlim_seconds = [min(float(timestamps[0]), -0.01), xlim_max]
            omitted = kernel_name == "omissions"
            change = kernel_name in ["hits", "misses"]

            any_data = False
            for exp_level in ordered_exp:
                exp_df = ct_df[ct_df["experience_level"] == exp_level]
                traces = [
                    _pad_or_trim(v, target_len) for v in exp_df[weight_col].values
                    if v is not None and not (isinstance(v, float) and np.isnan(v))
                ]
                if not traces:
                    continue
                traces = np.vstack(traces)

                ax = utils.plot_mean_trace(
                    traces, timestamps,
                    ylabel="Kernel weights", legend_label=exp_level,
                    color=color_map[exp_level],
                    interval_sec=_interval_sec(timestamps),
                    xlim_seconds=xlim_seconds, linewidth=linewidth, alpha=0.25, ax=ax,
                )
                any_data = True

            if not any_data:
                ax.axis("off")
                continue

            if kernel_name not in ["licks", "running", "pupil"]:
                ax = utils.plot_flashes_on_trace(ax, timestamps, change=change, omitted=omitted, linewidth=1.5)
            ax.set_xlim(*xlim_seconds)

            ax.set_title(kernel_name, fontsize=10)
            ax.text(0.02, 0.95, f"c{int(cluster_id)}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8)
            ct_total = total_per_ct.get(cell_type, 0)
            if ct_total > 0:
                proportion = len(ct_df) / ct_total
                ax.text(0.98, 0.95, f"{proportion * 100:.1f}%", transform=ax.transAxes,
                        ha="right", va="top", fontsize=8)
            ax.set_ylabel(cell_type[:3] if c == 0 else "", rotation=0, ha="right",
                          va="center", fontsize=12, labelpad=18)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("")
            for spine in ax.spines.values():
                spine.set_visible(False)

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            if not ax.axison or len(ax.lines) == 0:
                continue
            xlim = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            x_range = xlim[1] - xlim[0]
            y_sb_len = (ymax - ymin) / 4
            x_sb_y = xlim[0] - x_range * 0.08

            show_y = (not share_y_across) or c == 0
            if show_y:
                ax.plot([x_sb_y, x_sb_y], [ymin, ymin + y_sb_len], color="k", linewidth=1.5, clip_on=False)
                ax.text(x_sb_y - x_range * 0.02, ymin + y_sb_len / 2, f"{y_sb_len:.3f}",
                        ha="right", va="center", fontsize=8, clip_on=False)

            trans = ax.get_xaxis_transform()
            ax.plot([xlim[0], xlim[0] + x_sb_seconds], [-0.1, -0.1], color="k", linewidth=1.5,
                    transform=trans, clip_on=False)
            if r == n_rows - 1:
                ax.text(xlim[0] + x_sb_seconds / 2, -0.17, f"{x_sb_seconds:.1f} s",
                        ha="center", va="top", fontsize=8, transform=trans, clip_on=False)

    plt.subplots_adjust(wspace=0.5, hspace=0.5)
    fig.suptitle("Cluster average kernel weights summary", y=0.98, fontsize=12)
    return fig, axes


# -------------------------------------------------------------------------
# Helpers — one per panel type. Kept tiny so the main function stays a
# layout loop. Each helper assumes the axis is already created.
# -------------------------------------------------------------------------

METRIC_YLIM = (0.0, 1.0)
DEPTH_YLIM  = (0.0, 0.4)


def _default_group_titles():
    """Column-group titles, paired position-by-position with `_default_cluster_kernel_pairs()`.
    The title at index i describes the cluster column at index i for every cell type, so
    if you reorder one you must reorder the other.
    """
    return [
        'Novelty\nmodulated',
        'Novel+\nencoding',
        'Familiar\nselective',
        'Task\nmodulated',
        'Behavior\nmodulated',
    ]


def _default_cluster_kernel_pairs():
    """Canonical mapping from cell type -> (cluster IDs, kernel labels) used by every
    plot in this notebook. Columns line up with `_default_group_titles()`.
    """
    # return {
    #     "Excitatory":     ([2, 3, 4, 11, 12], ["all-images", "all-images", "all-images", "hits", "pupil"]),
    #     "Sst Inhibitory": ([6, 3, 4, 10, 12], ["all-images", "all-images", "all-images", "hits", "pupil"]),
    #     "Vip Inhibitory": ([2, 9, 8, 11, 12], ["all-images",  "omissions", "omissions",  "hits", "pupil"]),
    # }

    return {
        "Excitatory":     ([2, 3, 4, 10], ["all-images", "all-images", "all-images", "hits", ]),
        "Sst Inhibitory": ([6, 3, 4, 10], ["all-images", "all-images", "all-images", "hits", ]),
        "Vip Inhibitory": ([2, 9, 8, 11], ["all-images",  "omissions", "omissions",  "hits",]),

        # "Vip Inhibitory": ([2, 9, 8, 11], ["all-images",  "all-images", "all-images",  "hits",]),
    }


def _stack_traces(exp_df):
    """Stack mean_trace arrays for one experience level into (n_cells, n_t)."""
    vals = [
        np.asarray(t) for t in exp_df['mean_trace'].values
        if t is not None and not (isinstance(t, float) and np.isnan(t))
    ]
    if not vals:
        return None
    return np.vstack(vals)




def _draw_trace_panel(ax, mdf, cluster_id, cell_type, kernel_name,
                      ordered_exp, color_map, flash_flags, time_windows,
                      ref, total_per_ct, linewidth, show_row_label,
                      fill_alpha=0.2):
    """Mean response trace overlay across experience levels. Returns True if drawn."""
    if mdf is None:
        return False
    sub_df = mdf[(mdf['cluster_id'] == cluster_id) & (mdf['cell_type'] == cell_type)]
    if len(sub_df) == 0 or 'mean_trace' not in sub_df.columns:
        return False
    timestamps = np.asarray(sub_df['trace_timestamps'].values[0])
    if len(timestamps) == 0:
        return False

    omitted, change = flash_flags[kernel_name]
    xlim_seconds = time_windows[kernel_name]
    interval_sec = 0.2 if np.max(timestamps) < 0.7 else (0.5 if np.max(timestamps) < 1 else 1)

    # Draw back-to-front so specific experience levels sit on top: Novel foremost,
    # then Familiar, then Novel+ behind (later-drawn traces overlay earlier ones).
    def _zorder_key(lvl):
        if lvl.startswith('Novel') and '+' in lvl:
            return 0  # Novel+ farthest back (drawn first)
        if lvl.startswith('Novel'):
            return 2  # Novel foremost (drawn last)
        return 1      # Familiar in the middle
    draw_order = sorted(ordered_exp, key=_zorder_key)

    drew_anything = False
    for exp_level in draw_order:
        traces = _stack_traces(sub_df[sub_df['experience_level'] == exp_level])
        if traces is None:
            continue
            if len(traces) == 0:
                continue
        ax = utils.plot_mean_trace(
            traces, timestamps, ylabel='Response', legend_label=exp_level,
            color=color_map[exp_level], interval_sec=interval_sec,
            xlim_seconds=xlim_seconds, linewidth=linewidth, alpha=fill_alpha, ax=ax,
        )
        drew_anything = True

    if not drew_anything:
        return False

    ax = utils.plot_flashes_on_trace(ax, timestamps, change=change, omitted=omitted, linewidth=1.5)
    ax.set_xlim(*xlim_seconds)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.2 * (ymax - ymin))

    ax.set_title(f'Cluster {int(cluster_id)}', fontsize=9, color='k')

    # tiny pie inset showing this cluster's share of cells in the cell type
    ct_total = total_per_ct.get(cell_type, 0)
    if ct_total > 0:
        cluster_cells = ref[(ref['cluster_id'] == cluster_id) & (ref['cell_type'] == cell_type)]
        proportion = len(cluster_cells) / ct_total
        _add_proportion_pie(ax, proportion)

    # cell-type label on the leftmost trace panel — placed well to the left of
    # the y-scale bar text so they don't overlap
    if show_row_label:
        ax.text(-0.55, 0.5, cell_type, transform=ax.transAxes,
                rotation=90, rotation_mode='anchor',
                ha='center', va='center', fontsize=12)
    ax.set_ylabel('')
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel('')
    for spine in ax.spines.values():
        spine.set_visible(False)
    return True


def _add_proportion_pie(parent_ax, proportion, color='dimgray'):
    """Tiny pie chart on the upper-left edge of `parent_ax` showing one wedge of size `proportion`,
    with a small percentage label to the left of the pie.
    """
    pie_x0, pie_y0, pie_w, pie_h = -0.10, 0.78, 0.22, 0.22
    pie_ax = parent_ax.inset_axes([pie_x0, pie_y0, pie_w, pie_h])
    pie_ax.pie(
        [proportion, 1 - proportion],
        colors=[color, 'white'],
        startangle=90, counterclock=True,
        wedgeprops={'edgecolor': 'k', 'linewidth': 0.5},
    )
    pie_ax.set_aspect('equal')
    parent_ax.text(
        pie_x0 - 0.02, pie_y0 + pie_h / 2, f'{proportion * 100:.0f}%',
        transform=parent_ax.transAxes, ha='right', va='center', fontsize=8,
    )


def _format_side_axis(ax, is_leftmost, ylim):
    """
    Spines stay; tick marks are hidden. Only the leftmost panel of each row shows
    its ymin/ymax tick labels (on the left side). No ylabel — the column meaning
    is shown in the panel title on the top row instead.
    """
    ymin, ymax = ylim
    ax.set_yticks([ymin, ymax])
    ax.set_ylabel('')
    if is_leftmost:
        ax.tick_params(axis='y', length=0, labelsize=7,
                       left=False, right=False, labelleft=True, labelright=False)
    else:
        ax.tick_params(axis='y', length=0,
                       left=False, right=False, labelleft=False, labelright=False)


def _draw_metric_panel(ax, response_metrics, cre_line, cluster_id, metric,
                       ordered_exp, color_map, is_leftmost,
                       show_xticklabels=False, dashed_line_at=0.5,
                       ylabel_text=None):
    """Boxplot of `metric` for one (cre_line, cluster_id), split by experience level.
    Pass `dashed_line_at=None` to skip the horizontal reference line.
    Pass `ylabel_text` to label the y-axis on the leftmost panel.
    """
    import seaborn as sns
    import visual_behavior.visualization.ophys.platform_paper_figures as ppf

    data = response_metrics[
        (response_metrics['cre_line'] == cre_line) &
        (response_metrics['cluster_id'] == cluster_id)
    ]
    if len(data) == 0 or metric not in data.columns:
        ax.axis('off')
        return False
    # Use a dict palette keyed by experience_level so seaborn maps colors by name
    # rather than by hue-order, which can vary panel to panel.
    palette = {lvl: color_map[lvl] for lvl in ordered_exp}
    sns.boxplot(
        data=data, x='experience_level', y=metric,
        order=ordered_exp, hue='experience_level', hue_order=ordered_exp,
        palette=palette, legend=False,
        showfliers=False, width=0.6, boxprops=dict(alpha=0.7), ax=ax,
    )
    ax.set_ylim(*METRIC_YLIM)
    if dashed_line_at is not None:
        ax.axhline(dashed_line_at, color='gray', linestyle='--', linewidth=0.75)

    # ANOVA across experience levels. If significant, drop a star above the
    # middle boxplot (x=1) and expand the ylim a little to make room.
    if data['experience_level'].nunique() >= 2:
        anova, _ = ppf.test_significant_metric_averages(
            data, metric, column_to_compare='experience_level',
        )
        pval = getattr(anova, 'pvalue', None)
        if pval is not None and not np.isnan(pval) and pval < 0.05:
            ymax = ax.get_ylim()[1]
            ax.text(1, ymax-0.1, '*', fontsize=15, ha='center', va='bottom',
                    color='k', clip_on=False)
            ax.set_ylim(top=ymax * 1.15)

    if show_xticklabels:
        ax.set_xticks(range(len(ordered_exp)))
        ax.set_xticklabels(utils.get_abbreviated_experience_levels(), fontsize=9)
        ax.set_xlabel('')
    else:
        ax.set_xticks([]); ax.set_xlabel('')
    ax.tick_params(axis='x', length=0)
    _format_side_axis(ax, is_leftmost, METRIC_YLIM)
    if is_leftmost and ylabel_text:
        ax.set_ylabel(ylabel_text, fontsize=7)
    return True


def _draw_depth_panel(ax, n_cells_table, cre_line, cluster_id, depth_metric,
                      significance_col, binned_depths, depth_palette,
                      is_leftmost, ylim=DEPTH_YLIM, show_xticklabels=False,
                      ylabel_text=None):
    """Bar chart of `fraction_cells_location` across binned_depth for one (cre_line, cluster_id).
    Pass ylim=None to let matplotlib auto-scale (useful when sharing y across a row).
    Pass `ylabel_text` to label the y-axis on the leftmost panel.
    """
    import seaborn as sns
    data = n_cells_table[
        (n_cells_table['cre_line'] == cre_line) &
        (n_cells_table['cluster_id'] == cluster_id)
    ]
    if len(data) == 0:
        ax.axis('off')
        return False
    # Map palette by depth value so colors are consistent regardless of which
    # depths are present in this particular cluster.
    palette_dict = {d: depth_palette[i] for i, d in enumerate(binned_depths)}
    sns.barplot(
        data=data, x='binned_depth', y=depth_metric,
        order=binned_depths, hue='binned_depth', hue_order=binned_depths,
        palette=palette_dict, legend=False,
        width=0.7, ax=ax,
    )
    if ylim is not None:
        ax.set_ylim(*ylim)
    if data[significance_col].any():
        ax.text(0.5, 0.92, '*', fontsize=18, color='k',
                ha='center', va='top', transform=ax.transAxes)
    if show_xticklabels:
        ax.set_xticks(range(len(binned_depths)))
        ax.set_xticklabels([f'{int(d)}' for d in binned_depths], fontsize=7, rotation=45)
        ax.set_xlabel('')
    else:
        ax.set_xticks([]); ax.set_xlabel('')
    ax.tick_params(axis='x', length=0)
    final_ylim = ylim if ylim is not None else ax.get_ylim()
    _format_side_axis(ax, is_leftmost, final_ylim)
    if is_leftmost and ylabel_text:
        ax.set_ylabel(ylabel_text, fontsize=7)
    return True



def plot_mean_cluster_response_profiles(
    image_mdf,
    change_mdf,
    omission_mdf,
    cluster_kernel_pairs=None,
    linewidth=1,
    x_sb_seconds=0.5,
    apply_peak_threshold=False, peak_scope='trace',
    data_type='events',
    fig=None,
    bbox=None,
    wspace=0.45,
    hspace=0.6,
    fontsize_scale=1.0,
    fill_alpha=0.25,
):
    """
    Compact version of plot_main_cluster_properties showing only the mean response
    trace overlays for each (cell_type, cluster_id), with group titles on top.
    Reuses the `_draw_trace_panel` and `_add_proportion_pie` helpers defined alongside
    plot_main_cluster_properties.
    apply_peak_threshold: if True, drop peak-outlier cells globally (per-cell, across all three
        response dfs) using the data_type-specific threshold from utils.get_peak_threshold.
    """
    if cluster_kernel_pairs is None:
        cluster_kernel_pairs = _default_cluster_kernel_pairs()

    def _clean(mdf):
        return mdf[mdf['cluster_id'].notna() & mdf['experience_level'].notna() & mdf['cell_type'].notna()]
    image_mdf = _clean(image_mdf)
    change_mdf = _clean(change_mdf)
    omission_mdf = _clean(omission_mdf)

    if apply_peak_threshold:
        image_mdf, change_mdf, omission_mdf = utils.drop_peak_outliers_across(
            [image_mdf, change_mdf, omission_mdf], data_type=data_type, scope=peak_scope)

    mdf_for_kernel = {"all-images": change_mdf, "omissions": omission_mdf,
                      "hits": change_mdf, "pupil": omission_mdf}
    flash_flags    = {"all-images": (False, True), "omissions": (True, False),
                      "hits": (False, True), "pupil": (True, False)}
    time_windows   = {"all-images": [-1, 0.75], "omissions": [-1, 1.5],
                      "hits": [-1, 0.75], "pupil": [-1, 1.5]}

    available_exp = pd.unique(pd.concat([
        image_mdf['experience_level'], change_mdf['experience_level'], omission_mdf['experience_level']
    ]))
    g_exp = globals().get('experience_levels')
    ordered_exp = ([l for l in g_exp if l in available_exp]
                   if g_exp is not None else sorted(available_exp.tolist()))
    exp_colors = utils.get_experience_level_colors()
    color_map = {lvl: exp_colors[i % len(exp_colors)] for i, lvl in enumerate(ordered_exp)}

    ref = image_mdf.drop_duplicates('cell_specimen_id')
    total_per_ct = ref.groupby('cell_type').size().to_dict()

    cell_types = list(cluster_kernel_pairs.keys())
    n_rows = len(cell_types)
    n_cols = max(len(p[0]) for p in cluster_kernel_pairs.values())

    # use the shared defaults; wrap each title to 2 lines so it fits a narrow panel
    # group_titles = [t.replace(' ', '\n', 1) for t in _default_group_titles()]
    group_titles = _default_group_titles()

    # Smaller overall figure since we only have one panel per cluster column
    fig_w = n_cols * 1.4
    fig_h = n_rows * 1.4
    if fig is None:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
        own_fig = True
    else:
        # embed into a sub-region (bbox) of an existing composite figure
        axes = np.array(
            utils.placeAxesOnGrid(fig, dim=(n_rows, n_cols), xspan=[0, 1], yspan=[0, 1],
                                  bbox=bbox, wspace=wspace, hspace=hspace),
            dtype=object).reshape(n_rows, n_cols)
        own_fig = False

    for r, cell_type in enumerate(cell_types):
        clusters_list, kernels_list = cluster_kernel_pairs[cell_type]
        for c in range(n_cols):
            ax = axes[r, c]
            if c >= len(clusters_list):
                ax.axis('off')
                continue
            cluster_id  = clusters_list[c]
            kernel_name = kernels_list[c]
            drew = _draw_trace_panel(
                ax, mdf_for_kernel.get(kernel_name), cluster_id, cell_type,
                kernel_name, ordered_exp, color_map, flash_flags, time_windows,
                ref, total_per_ct, linewidth,
                show_row_label=(c == 0),
                fill_alpha=fill_alpha,
            )
            if not drew:
                ax.axis('off')

    # per-panel y scale bar + bottom-row x scale bar
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            if not ax.axison or len(ax.lines) == 0:
                continue
            xlim = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            x_range = xlim[1] - xlim[0]
            y_sb_len = (ymax - ymin) / 4
            x_sb_y = xlim[0] - x_range * 0.08

            ax.plot([x_sb_y, x_sb_y], [ymin, ymin + y_sb_len],
                    color='k', linewidth=1.5, clip_on=False)
            ax.text(x_sb_y - x_range * 0.02, ymin + y_sb_len / 2, f"{y_sb_len:.3f}",
                    ha='right', va='center', fontsize=7, clip_on=False)
            if r == n_rows - 1:
                trans = ax.get_xaxis_transform()
                ax.plot([xlim[0], xlim[0] + x_sb_seconds], [-0.1, -0.1],
                        color='k', linewidth=1.5, transform=trans, clip_on=False)
                ax.text(xlim[0] + x_sb_seconds / 2, -0.17, f"{x_sb_seconds:.1f} s",
                        ha='center', va='top', fontsize=8, transform=trans, clip_on=False)

    if own_fig:
        plt.subplots_adjust(wspace=0.45, hspace=0.6, top=0.80)

    # group titles centered over each column
    title_dy = 0.09 if own_fig else 0.02
    for c, title in enumerate(group_titles[:n_cols]):
        ax = axes[0, c]
        pos = ax.get_position()
        x_center = (pos.x0 + pos.x1) / 2
        fig.text(x_center, pos.y1 + title_dy, title,
                 ha='center', va='bottom', fontsize=11 * fontsize_scale, fontweight='bold')

    return fig, axes



# -------------------------------------------------------------------------
# Compact-layout helpers — same row/column structure as
# plot_mean_cluster_response_profiles (3 cell types × 5 clusters), but
# showing one metric boxplot or one depth-distribution barplot per panel.
# Both functions accept transpose=True (default) to flip rows and columns
# so the layout matches plot_mean_cluster_response_profiles_transposed:
# rows = cluster categories, columns = cell types.
# -------------------------------------------------------------------------

# _default_cluster_kernel_pairs() and _default_group_titles() are defined in the
# main helpers cell (fea371df) so the same defaults are shared by every cluster
# plot in this notebook.

_CELL_TYPE_TO_CRE = {
    'Excitatory':     'Slc17a7-IRES2-Cre',
    'Sst Inhibitory': 'Sst-IRES-Cre',
    'Vip Inhibitory': 'Vip-IRES-Cre',
}


def _resolve_layout(cluster_kernel_pairs, transpose):
    """Return (n_rows, n_cols, cell_types, panel_at) for the requested orientation.
    `panel_at(r, c)` returns the (cell_type, cluster_index) shown at axes[r, c],
    or (None, None) if no cluster is assigned in that slot.
    """
    cell_types = list(cluster_kernel_pairs.keys())
    n_cell_types = len(cell_types)
    n_clusters = max(len(p[0]) for p in cluster_kernel_pairs.values())

    if transpose:
        n_rows, n_cols = n_clusters, n_cell_types

        def panel_at(r, c):
            cell_type = cell_types[c]
            clusters_list = cluster_kernel_pairs[cell_type][0]
            if r >= len(clusters_list):
                return None, None
            return cell_type, r
    else:
        n_rows, n_cols = n_cell_types, n_clusters

        def panel_at(r, c):
            cell_type = cell_types[r]
            clusters_list = cluster_kernel_pairs[cell_type][0]
            if c >= len(clusters_list):
                return None, None
            return cell_type, c

    return n_rows, n_cols, cell_types, panel_at


def _add_outer_labels(fig, axes, cell_types, group_titles, transpose):
    """Add the group titles + cell-type labels in the right place for each orientation."""
    if transpose:
        # rows = cluster categories, columns = cell types
        n_rows = axes.shape[0]
        n_cols = axes.shape[1]
        # column headers (cell types) above the top row — match
        # plot_mean_cluster_response_profiles_transposed (y1 + 0.06, size 11)
        for c, cell_type in enumerate(cell_types):
            bbox = axes[0, c].get_position()
            x_center = (bbox.x0 + bbox.x1) / 2
            fig.text(x_center, bbox.y1 + 0.06, cell_type,
                     ha='center', va='bottom', fontsize=11, fontweight='bold')
        # row labels (cluster categories) on the leftmost column, rotated vertical.
        # Placed further left than the transposed-trace version because these panels
        # also carry a y-axis label ("Image selectivity" / "Fraction cells").
        for r, title in enumerate(group_titles[:n_rows]):
            axes[r, 0].text(-1.5, 0.5, title, transform=axes[r, 0].transAxes,
                            rotation=90, rotation_mode='anchor',
                            ha='center', va='center', fontsize=11, fontweight='bold')
    else:
        # rows = cell types, columns = cluster categories
        n_cols = axes.shape[1]
        for c, title in enumerate(group_titles[:n_cols]):
            bbox = axes[0, c].get_position()
            x_center = (bbox.x0 + bbox.x1) / 2
            fig.text(x_center, bbox.y1 + 0.09, title,
                     ha='center', va='bottom', fontsize=11, fontweight='bold')
        for r, cell_type in enumerate(cell_types):
            ax = axes[r, 0]
            ax.text(-0.55, 0.5, cell_type, transform=ax.transAxes,
                    rotation=90, rotation_mode='anchor',
                    ha='center', va='center', fontsize=12)



def plot_mean_cluster_response_profiles_transposed(
    image_mdf,
    change_mdf,
    omission_mdf,
    cluster_kernel_pairs=None,
    linewidth=1,
    x_sb_seconds=0.5,
    apply_peak_threshold=False, peak_scope='trace',
    data_type='events',
):
    """
    Transposed version of plot_mean_cluster_response_profiles:
        rows    = cluster categories (e.g. "Familiar selective", "Novelty modulated", ...)
        columns = cell types (Excitatory, Sst Inhibitory, Vip Inhibitory)
    Reuses `_draw_trace_panel` from the helpers cell.
    apply_peak_threshold: if True, drop peak-outlier cells globally (per-cell, across all three
        response dfs) using the data_type-specific threshold from utils.get_peak_threshold.
    """
    if cluster_kernel_pairs is None:
        cluster_kernel_pairs = _default_cluster_kernel_pairs()

    def _clean(mdf):
        return mdf[mdf['cluster_id'].notna() & mdf['experience_level'].notna() & mdf['cell_type'].notna()]
    image_mdf = _clean(image_mdf)
    change_mdf = _clean(change_mdf)
    omission_mdf = _clean(omission_mdf)

    if apply_peak_threshold:
        image_mdf, change_mdf, omission_mdf = utils.drop_peak_outliers_across(
            [image_mdf, change_mdf, omission_mdf], data_type=data_type, scope=peak_scope)

    mdf_for_kernel = {"all-images": change_mdf, "omissions": omission_mdf,
                      "hits": change_mdf, "pupil": omission_mdf}
    flash_flags    = {"all-images": (False, True), "omissions": (True, False),
                      "hits": (False, True), "pupil": (True, False)}
    time_windows   = {"all-images": [-1, 0.75], "omissions": [-1, 1.5],
                      "hits": [-1, 0.75], "pupil": [-1, 1.5]}

    available_exp = pd.unique(pd.concat([
        image_mdf['experience_level'], change_mdf['experience_level'], omission_mdf['experience_level']
    ]))
    g_exp = globals().get('experience_levels')
    ordered_exp = ([l for l in g_exp if l in available_exp]
                   if g_exp is not None else sorted(available_exp.tolist()))
    exp_colors = utils.get_experience_level_colors()
    color_map = {lvl: exp_colors[i % len(exp_colors)] for i, lvl in enumerate(ordered_exp)}

    ref = image_mdf.drop_duplicates('cell_specimen_id')
    total_per_ct = ref.groupby('cell_type').size().to_dict()

    cell_types = list(cluster_kernel_pairs.keys())
    n_cols = len(cell_types)
    n_rows = max(len(p[0]) for p in cluster_kernel_pairs.values())

    # row labels (cluster categories) from the shared defaults, wrapped to 2 lines
    # row_labels = [t.replace(' ', '\n', 1) for t in _default_group_titles()]
    row_labels = _default_group_titles()

    fig_w = n_cols * 1.5
    fig_h = n_rows * 1.2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    for c, cell_type in enumerate(cell_types):
        clusters_list, kernels_list = cluster_kernel_pairs[cell_type]
        for r in range(n_rows):
            ax = axes[r, c]
            if r >= len(clusters_list):
                ax.axis('off')
                continue
            cluster_id  = clusters_list[r]
            kernel_name = kernels_list[r]
            # row-label is only shown on the leftmost column of each row;
            # we'll add it ourselves below so suppress the helper's row label here
            drew = _draw_trace_panel(
                ax, mdf_for_kernel.get(kernel_name), cluster_id, cell_type,
                kernel_name, ordered_exp, color_map, flash_flags, time_windows,
                ref, total_per_ct, linewidth,
                show_row_label=False,
            )
            if not drew:
                ax.axis('off')
                continue
            # keep the helper's "Cluster N" title on every panel; cell-type column
            # headers are placed above row 0 separately below.
            ax.set_title(f'Cluster {int(cluster_id)}', fontsize=9, color='k')

    # per-panel y scale bar + bottom-row x scale bar
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            if not ax.axison or len(ax.lines) == 0:
                continue
            xlim = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            x_range = xlim[1] - xlim[0]
            y_sb_len = (ymax - ymin) / 4
            x_sb_y = xlim[0] - x_range * 0.08

            ax.plot([x_sb_y, x_sb_y], [ymin, ymin + y_sb_len],
                    color='k', linewidth=1.5, clip_on=False)
            ax.text(x_sb_y - x_range * 0.02, ymin + y_sb_len / 2, f"{y_sb_len:.3f}",
                    ha='right', va='center', fontsize=7, clip_on=False)
            if r == n_rows - 1:
                trans = ax.get_xaxis_transform()
                ax.plot([xlim[0], xlim[0] + x_sb_seconds], [-0.1, -0.1],
                        color='k', linewidth=1.5, transform=trans, clip_on=False)
                ax.text(xlim[0] + x_sb_seconds / 2, -0.17, f"{x_sb_seconds:.1f} s",
                        ha='center', va='top', fontsize=8, transform=trans, clip_on=False)

    plt.subplots_adjust(wspace=0.45, hspace=0.7, top=0.85, left=0.18)

    # row labels (cluster category) on the leftmost column, rotated vertical
    for r, label in enumerate(row_labels[:n_rows]):
        ax = axes[r, 0]
        if not ax.axison:
            continue
        ax.text(-0.7, 0.5, label, transform=ax.transAxes,
                rotation=90, rotation_mode='anchor',
                ha='center', va='center', fontsize=11, fontweight='bold')

    # column headers (cell types) above the top row, clear of the "Cluster N" titles
    for c, cell_type in enumerate(cell_types):
        bbox = axes[0, c].get_position()
        x_center = (bbox.x0 + bbox.x1) / 2
        fig.text(x_center, bbox.y1 + 0.06, cell_type,
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    return fig, axes




# -------------------------------------------------------------------------
# Metric grid
# -------------------------------------------------------------------------

def plot_cluster_metric_panels(
    response_metrics,
    metric='lifetime_sparseness_images',
    ylabel='Image selectivity',
    cluster_kernel_pairs=None,
    dashed_line_at=0.5,
    transpose=True,
):
    """Boxplot of `metric` × experience_level, one panel per (cell_type, cluster_id).
    transpose=True (default): rows = cluster categories, columns = cell types.
    """
    if cluster_kernel_pairs is None:
        cluster_kernel_pairs = _default_cluster_kernel_pairs()

    # experience-level order + colors (match the main plot)
    g_exp = globals().get('experience_levels')
    available_exp = pd.unique(response_metrics['experience_level'])
    ordered_exp = ([l for l in g_exp if l in available_exp]
                   if g_exp is not None else sorted(available_exp.tolist()))
    exp_colors = utils.get_experience_level_colors()
    color_map = {lvl: exp_colors[i % len(exp_colors)] for i, lvl in enumerate(ordered_exp)}

    n_rows, n_cols, cell_types, panel_at = _resolve_layout(cluster_kernel_pairs, transpose)
    # transposed plots match plot_mean_cluster_response_profiles_transposed, slightly
    # narrower because these panels carry less detail than the trace panels.
    if transpose:
        fig_w, fig_h = n_cols * 0.9, n_rows * 1.2
    else:
        fig_w, fig_h = n_cols * 1.1, n_rows * 1.4
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            cell_type, cluster_idx = panel_at(r, c)
            if cell_type is None:
                ax.axis('off')
                continue
            cluster_id = cluster_kernel_pairs[cell_type][0][cluster_idx]
            cre_line = _CELL_TYPE_TO_CRE.get(cell_type)
            _draw_metric_panel(
                ax, response_metrics, cre_line, cluster_id, metric,
                ordered_exp, color_map, is_leftmost=(c == 0),
                show_xticklabels=(r == n_rows - 1),
                dashed_line_at=dashed_line_at,
                ylabel_text=ylabel,
            )
            if ax.axison:
                ax.set_title(f'Cluster {int(cluster_id)}', fontsize=9)

    if transpose:
        plt.subplots_adjust(wspace=0.45, hspace=0.7, top=0.85, left=0.24)
    else:
        plt.subplots_adjust(wspace=0.45, hspace=0.6, top=0.80, left=0.15)
    group_titles = _default_group_titles()
    cell_types = [cell_type[:3] for cell_type in cell_types] 
    _add_outer_labels(fig, axes, cell_types, group_titles, transpose)
    return fig, axes


# -------------------------------------------------------------------------
# Depth grid
# -------------------------------------------------------------------------

def plot_cluster_depth_panels(
    cluster_meta,
    cluster_kernel_pairs=None,
    transpose=True,):

    """Barplot of `fraction_cells_location` × binned_depth, one panel per (cell_type, cluster_id).
    transpose=True (default): rows = cluster categories, columns = cell types.
    """
    import seaborn as sns

    if cluster_kernel_pairs is None:
        cluster_kernel_pairs = _default_cluster_kernel_pairs()

    n_cells_table = processing.get_cluster_proportion_stats_for_locations(
        cluster_meta, location='binned_depth'
    ).reset_index()
    depth_metric = 'fraction_cells_location'
    significance_col = 'bh_significant'
    binned_depths = sorted(n_cells_table['binned_depth'].unique())
    depth_palette = sns.color_palette('gray', max(len(binned_depths), 2))

    n_rows, n_cols, cell_types, panel_at = _resolve_layout(cluster_kernel_pairs, transpose)
    if transpose:
        fig_w, fig_h = n_cols * 0.8, n_rows * 1.2
    else:
        fig_w, fig_h = n_cols * 1.1, n_rows * 1.4
    # sharey='row' so panels in the same row share a y-scale
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h),
                             squeeze=False, sharey='row')

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            cell_type, cluster_idx = panel_at(r, c)
            if cell_type is None:
                ax.axis('off')
                continue
            cluster_id = cluster_kernel_pairs[cell_type][0][cluster_idx]
            cre_line = _CELL_TYPE_TO_CRE.get(cell_type)
            # ylim=None lets matplotlib auto-scale per row; sharey='row' aligns within the row.
            _draw_depth_panel(
                ax, n_cells_table, cre_line, cluster_id, depth_metric,
                significance_col, binned_depths, depth_palette,
                is_leftmost=(c == 0), ylim=None,
                show_xticklabels=(r == n_rows - 1),
                ylabel_text='Fraction cells',
            )
            if ax.axison:
                ax.set_title(f'Cluster {int(cluster_id)}', fontsize=9)

    # sharey='row' settles the final row ylim only after every panel is drawn,
    # so fix up the leftmost panel's ymin/ymax tick labels per row now.
    for r in range(n_rows):
        leftmost = axes[r, 0]
        if not leftmost.axison:
            continue
        ymin, ymax = leftmost.get_ylim()
        leftmost.set_yticks([ymin, ymax])
        leftmost.set_yticklabels([f'{ymin:.2f}', f'{ymax:.2f}'], fontsize=7)

    if transpose:
        plt.subplots_adjust(wspace=0.45, hspace=0.7, top=0.85, left=0.24)
    else:
        plt.subplots_adjust(wspace=0.45, hspace=0.6, top=0.80, left=0.15)
    group_titles = _default_group_titles()
    cell_types = [cell_type[:3] for cell_type in cell_types]  
    _add_outer_labels(fig, axes, cell_types, group_titles, transpose)
    return fig, axes



# -------------------------------------------------------------------------
# Main function
# -------------------------------------------------------------------------

def plot_main_cluster_properties(
    image_mdf,
    change_mdf,
    omission_mdf,
    response_metrics,
    cluster_meta,
    metric='lifetime_sparseness_images',
    ylabel='Image selectivity',
    cluster_kernel_pairs=None,
    linewidth=1,
    share_y_across=True,
    x_sb_seconds=0.5,
    dashed_line_at=0.5,
    apply_peak_threshold=False, peak_scope='trace',
    data_type='events',
):
    """
    For each (cell_type, cluster_id) cell in the layout, draws a triplet of panels:
        [ mean response trace overlay | metric boxplot | depth-distribution bars ]

    Rows = cell types, columns = cluster triplets defined by `cluster_kernel_pairs`.
    Metric panels use a fixed y-range of (0, 1); depth panels use (0, 0.4).
    Only the rightmost metric/depth panels in each row carry tick labels and y-axis labels,
    placed on the right to avoid overlap with the trace panels.
    apply_peak_threshold: if True, drop peak-outlier cells globally (per-cell, across the three
        response dfs) using the data_type-specific threshold from utils.get_peak_threshold.
    """
    import seaborn as sns
    from matplotlib.patches import Patch

    # ---- defaults ----
    if cluster_kernel_pairs is None:
        cluster_kernel_pairs = _default_cluster_kernel_pairs()

    # ---- clean mdfs ----
    def _clean(mdf):
        return mdf[mdf['cluster_id'].notna() & mdf['experience_level'].notna() & mdf['cell_type'].notna()]
    image_mdf = _clean(image_mdf)
    change_mdf = _clean(change_mdf)
    omission_mdf = _clean(omission_mdf)

    if apply_peak_threshold:
        image_mdf, change_mdf, omission_mdf = utils.drop_peak_outliers_across(
            [image_mdf, change_mdf, omission_mdf], data_type=data_type, scope=peak_scope)

    # ---- per-kernel lookup tables ----
    mdf_for_kernel = {"all-images": change_mdf, "omissions": omission_mdf,
                      "hits": change_mdf, "pupil": omission_mdf}
    flash_flags    = {"all-images": (False, True), "omissions": (True, False),
                      "hits": (False, True), "pupil": (True, False)}
    time_windows   = {"all-images": [-1, 0.75], "omissions": [-1, 1.5],
                      "hits": [-1, 0.75], "pupil": [-1, 1.5]}

    # ---- precomputed tables for the new panels ----
    n_cells_table = processing.get_cluster_proportion_stats_for_locations(
        cluster_meta, location='binned_depth'
    ).reset_index()
    depth_metric = 'fraction_cells_location'
    significance_col = 'bh_significant'
    binned_depths = sorted(n_cells_table['binned_depth'].unique())
    depth_palette = sns.color_palette('gray', max(len(binned_depths), 2))

    cell_type_to_cre = {
        'Excitatory':     'Slc17a7-IRES2-Cre',
        'Sst Inhibitory': 'Sst-IRES-Cre',
        'Vip Inhibitory': 'Vip-IRES-Cre',
    }

    # ---- experience-level ordering and colors ----
    available_exp = pd.unique(pd.concat([
        image_mdf['experience_level'], change_mdf['experience_level'], omission_mdf['experience_level']
    ]))
    g_exp = globals().get('experience_levels')
    ordered_exp = ([l for l in g_exp if l in available_exp]
                   if g_exp is not None else sorted(available_exp.tolist()))
    exp_colors = utils.get_experience_level_colors()
    color_map = {lvl: exp_colors[i % len(exp_colors)] for i, lvl in enumerate(ordered_exp)}

    # ---- counts used for the "% of cell type" annotation ----
    ref = image_mdf.drop_duplicates('cell_specimen_id')
    total_per_ct = ref.groupby('cell_type').size().to_dict()

    # ---- figure layout: each cluster gets a triplet of axes [trace | metric | depth],
    #      with a thin spacer column between triplets so the depth panel's tick labels
    #      don't bump into the next trace panel's y-scale bar ----
    cell_types = list(cluster_kernel_pairs.keys())
    n_rows = len(cell_types)
    n_cluster_cols = max(len(p[0]) for p in cluster_kernel_pairs.values())
    triplet_widths = [3, 1, 1]                          # trace : metric : depth
    spacer_width = 0.3                                  # gap between triplets
    width_ratios = []
    for i in range(n_cluster_cols):
        width_ratios.extend(triplet_widths)
        if i < n_cluster_cols - 1:
            width_ratios.append(spacer_width)
    n_panel_cols = len(width_ratios)
    cols_per_triplet = 4                                # 3 panels + 1 spacer (last triplet has no trailing spacer)

    # group titles spanning each triplet (top of figure)
    group_titles = _default_group_titles()

    # Top-row titles for the metric and depth columns (replace per-panel ylabels).
    # Convert the user's metric `ylabel` into a 2-line title so it fits a narrow panel.
    metric_title = ylabel if '\n' in ylabel else ylabel.replace(' ', '\n', 1)
    depth_title = 'Fraction\ncells'

    fig_w = sum(width_ratios) * 0.5
    fig_h = n_rows * 1.4
    fig, axes = plt.subplots(
        n_rows, n_panel_cols,
        figsize=(fig_w, fig_h),
        gridspec_kw={'width_ratios': width_ratios},
        squeeze=False,
    )

    # ---- per-row plotting ----
    for r, cell_type in enumerate(cell_types):
        clusters_list, kernels_list = cluster_kernel_pairs[cell_type]
        cre_line = cell_type_to_cre.get(cell_type)

        for c in range(n_cluster_cols):
            ax_trace  = axes[r, c * cols_per_triplet]
            ax_metric = axes[r, c * cols_per_triplet + 1]
            ax_depth  = axes[r, c * cols_per_triplet + 2]

            # blank out the whole triplet if no cluster is assigned in this slot
            if c >= len(clusters_list):
                for a in (ax_trace, ax_metric, ax_depth):
                    a.axis('off')
                continue

            cluster_id  = clusters_list[c]
            kernel_name = kernels_list[c]
            is_leftmost = (c == 0)

            # 1) trace panel
            drew = _draw_trace_panel(
                ax_trace, mdf_for_kernel.get(kernel_name), cluster_id, cell_type,
                kernel_name, ordered_exp, color_map, flash_flags, time_windows,
                ref, total_per_ct, linewidth,
                show_row_label=is_leftmost,
            )
            if not drew:
                ax_trace.axis('off')

            # 2) metric panel
            _draw_metric_panel(
                ax_metric, response_metrics, cre_line, cluster_id, metric,
                ordered_exp, color_map, is_leftmost=is_leftmost,
                dashed_line_at=dashed_line_at,
            )
            if r == 0 and ax_metric.axison:
                ax_metric.set_title(metric_title, fontsize=8)

            # 3) depth panel
            _draw_depth_panel(
                ax_depth, n_cells_table, cre_line, cluster_id, depth_metric,
                significance_col, binned_depths, depth_palette,
                is_leftmost=is_leftmost,
            )
            if r == 0 and ax_depth.axison:
                ax_depth.set_title(depth_title, fontsize=8)

    # ---- turn off the spacer columns so they don't draw any spines/ticks ----
    for r in range(n_rows):
        for c in range(n_cluster_cols - 1):
            axes[r, c * cols_per_triplet + 3].axis('off')

    # ---- scale bars on the trace panels (one per panel) ----
    for r in range(n_rows):
        for c in range(n_cluster_cols):
            ax = axes[r, c * cols_per_triplet]
            if not ax.axison or len(ax.lines) == 0:
                continue
            xlim = ax.get_xlim()
            ymin, ymax = ax.get_ylim()
            x_range = xlim[1] - xlim[0]
            y_sb_len = (ymax - ymin) / 4
            x_sb_y = xlim[0] - x_range * 0.08

            # one y-scale bar per panel (each panel has its own ylim)
            ax.plot([x_sb_y, x_sb_y], [ymin, ymin + y_sb_len],
                    color='k', linewidth=1.5, clip_on=False)
            ax.text(x_sb_y - x_range * 0.02, ymin + y_sb_len / 2, f"{y_sb_len:.3f}",
                    ha='right', va='center', fontsize=7, clip_on=False)
            if r == n_rows - 1:
                trans = ax.get_xaxis_transform()
                ax.plot([xlim[0], xlim[0] + x_sb_seconds], [-0.1, -0.1],
                        color='k', linewidth=1.5, transform=trans, clip_on=False)
                ax.text(xlim[0] + x_sb_seconds / 2, -0.17, f"{x_sb_seconds:.1f} s",
                        ha='center', va='top', fontsize=8, transform=trans, clip_on=False)

    # ---- figure-level legends, anchored to the top-right depth panel so they stay close ----
    anchor_ax = axes[0, -1]
    exp_handles = [Patch(facecolor=color_map[lvl], edgecolor='none', alpha=0.7, label=lvl)
                   for lvl in ordered_exp]
    depth_handles = [Patch(facecolor=depth_palette[i], edgecolor='none', label=f'{int(d)}')
                     for i, d in enumerate(binned_depths)]
    leg_exp = anchor_ax.legend(handles=exp_handles, title='Experience',
                               loc='upper left', bbox_to_anchor=(1.4, 1.25),
                               fontsize=7, title_fontsize=8, frameon=False)
    anchor_ax.add_artist(leg_exp)
    anchor_ax.legend(handles=depth_handles, title='Depth (µm)',
                     loc='upper left', bbox_to_anchor=(1.4, 0.4),
                     fontsize=7, title_fontsize=8, frameon=False)

    plt.subplots_adjust(wspace=0.6, hspace=0.6, top=0.80)

    # group titles span the full triplet (trace + metric + depth) at the top of the figure,
    # placed well above the per-panel "Cluster N" titles
    for c, title in enumerate(group_titles[:n_cluster_cols]):
        trace_ax = axes[0, c * cols_per_triplet]
        depth_ax = axes[0, c * cols_per_triplet + 2]
        x_left = trace_ax.get_position().x0
        x_right = depth_ax.get_position().x1
        x_center = (x_left + x_right) / 2
        y_top = trace_ax.get_position().y1
        fig.text(x_center, y_top + 0.09, title,
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    return fig, axes




