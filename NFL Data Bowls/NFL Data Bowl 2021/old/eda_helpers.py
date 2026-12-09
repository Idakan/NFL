from constants import *
from libraries import *

def offense_avg_excl(defense, offense, matchup_df):
    others = matchup_df[(matchup_df['possessionTeam'] == offense) &
                        (matchup_df['defendingTeam'] != defense)]
    return others['matchup_epa_mean'].mean()

def defense_avg_excl(offense, defense, matchup_df):
    others = matchup_df[(matchup_df['defendingTeam'] == defense) &
                        (matchup_df['possessionTeam'] != offense)]
    return others['matchup_epa_mean'].mean()

def offense_median_excl(defense, offense, matchup_df):
    others = matchup_df[(matchup_df['possessionTeam'] == offense) &
                        (matchup_df['defendingTeam'] != defense)]
    return others['matchup_epa_median'].median()

def defense_median_excl(offense, defense, matchup_df):
    others = matchup_df[(matchup_df['defendingTeam'] == defense) &
                        (matchup_df['possessionTeam'] != offense)]
    return others['matchup_epa_median'].median()