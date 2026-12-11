"""Shared third-party imports used by the NFL tracking project.

Project modules import this file with `from libraries import *` for backwards
compatibility with the notebook workflow. Keep it limited to dependencies used
by the supplied modules.
"""

import copy
import datetime
import pprint
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

from functools import reduce


from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    precision_score,
    recall_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

pp = pprint.PrettyPrinter(indent=4)
