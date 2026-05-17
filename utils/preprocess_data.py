import pandas as pd

# Load datasets
deliveries = pd.read_csv("deliveries.csv")
matches = pd.read_csv("matches.csv")

# Calculate first innings total
total_score_df = deliveries.groupby(
    ['match_id', 'inning']
)['total_runs'].sum().reset_index()

# Keep first innings totals
first_innings = total_score_df[
    total_score_df['inning'] == 1
]

# Rename column
first_innings = first_innings.rename(
    columns={'total_runs': 'first_innings_score'}
)

# Merge first innings score
deliveries = deliveries.merge(
    first_innings[['match_id', 'first_innings_score']],
    on='match_id'
)

# Keep only second innings
deliveries = deliveries[
    deliveries['inning'] == 2
]

# Current score during chase
deliveries['current_score'] = deliveries.groupby(
    'match_id'
)['total_runs'].cumsum()

# Runs left
deliveries['runs_left'] = (
    deliveries['first_innings_score']
    - deliveries['current_score']
)

# Balls bowled
deliveries['balls_bowled'] = (
    (deliveries['over'] - 1) * 6
    + deliveries['ball']
)

# Balls left
deliveries['balls_left'] = (
    120 - deliveries['balls_bowled']
)

# Handle wickets
deliveries['player_dismissed'] = deliveries[
    'player_dismissed'
].fillna(0)

deliveries['wicket'] = deliveries[
    'player_dismissed'
].apply(lambda x: 1 if x != 0 else 0)

# Wickets fallen
deliveries['wickets_fallen'] = deliveries.groupby(
    'match_id'
)['wicket'].cumsum()

# Wickets left
deliveries['wickets_left'] = (
    10 - deliveries['wickets_fallen']
)

# Current run rate
deliveries['current_run_rate'] = (
    deliveries['current_score'] * 6
) / deliveries['balls_bowled']

# Required run rate
deliveries['required_run_rate'] = (
    deliveries['runs_left'] * 6
) / deliveries['balls_left']

# Merge match winner info
matches = matches[['id', 'winner']]

deliveries = deliveries.merge(
    matches,
    left_on='match_id',
    right_on='id'
)

# Create target variable
deliveries['result'] = deliveries.apply(
    lambda row: 1
    if row['batting_team'] == row['winner']
    else 0,
    axis=1
)

# Remove invalid rows
deliveries = deliveries[
    deliveries['balls_left'] > 0
]

# Keep important columns
final_df = deliveries[[
    'batting_team',
    'bowling_team',
    'runs_left',
    'balls_left',
    'wickets_left',
    'current_run_rate',
    'required_run_rate',
    'result'
]]

# Remove missing values
final_df = final_df.dropna()

# Save processed dataset
final_df.to_csv(
    "processed_matches.csv",
    index=False
)

print("Processed dataset saved successfully!")