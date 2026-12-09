
# Data manipulation
import pandas as pd
import numpy as np
import datetime
import copy
from functools import reduce

# Web requests and parsing
import kaggle
import requests
import time
from urllib.request import urlopen
from bs4 import BeautifulSoup

# Image processing
from PIL import Image
from skimage import io
import ipywidgets
from IPython.display import Image, display
import matplotlib
matplotlib.use('Agg')

# Regular expressions and collections
import re
from collections import Counter, defaultdict

# Visualization
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.animation import FuncAnimation
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.backends.backend_agg import FigureCanvasAgg, FigureCanvasBase
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ipywidgets as widgets

# Machine Learning
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score, classification_report, adjusted_rand_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import xgboost as xgb
from sklearn.mixture import GaussianMixture

# Pretty printing
import pprint
pp = pprint.PrettyPrinter(indent=4)