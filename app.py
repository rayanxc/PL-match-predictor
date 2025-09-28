from flask import Flask, render_template, request, jsonify
import pickle
import requests
import pandas as pd

app = Flask(__name__)

# Load the original Win/Loss/Draw classifier model
with open('football_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

# --- NEW: football-data.org API CONFIGURATION ---
API_KEY = "YOUR_API_KEY_HERE"  # <-- IMPORTANT: PASTE YOUR KEY HERE
API_URL = "https://api.football-data.org/v4/"
PREMIER_LEAGUE_CODE = "PL" # The code for the Premier League

# --- DATA MAPPINGS ---
# Hardcoded logos for UI reliability
MOCK_TEAM_LOGOS = {
    "Arsenal": "https://media.api-sports.io/football/teams/42.png", "Aston Villa": "https://media.api-sports.io/football/teams/66.png",
    "Bournemouth": "https://media.api-sports.io/football/teams/35.png", "Brentford": "https://media.api-sports.io/football/teams/55.png",
    "Brighton": "https://media.api-sports.io/football/teams/51.png", "Chelsea": "https://media.api-sports.io/football/teams/49.png",
    "Crystal Palace": "https://media.api-sports.io/football/teams/52.png", "Everton": "https://media.api-sports.io/football/teams/45.png",
    "Fulham": "https://media.api-sports.io/football/teams/36.png", "Ipswich": "https://media.api-sports.io/football/teams/73.png",
    "Leicester": "https://media.api-sports.io/football/teams/46.png", "Liverpool": "https://media.api-sports.io/football/teams/40.png",
    "Man City": "https://media.api-sports.io/football/teams/50.png", "Man United": "https://media.api-sports.io/football/teams/33.png",
    "Newcastle": "https://media.api-sports.io/football/teams/34.png", "Nottingham Forest": "https://media.api-sports.io/football/teams/65.png",
    "Southampton": "https://media.api-sports.io/football/teams/41.png", "Tottenham": "https://media.api-sports.io/football/teams/47.png",
    "West Ham": "https://media.api-sports.io/football/teams/48.png", "Wolves": "https://media.api-sports.io/football/teams/39.png"
}
DISPLAY_TEAMS = sorted(list(MOCK_TEAM_LOGOS.keys()))

# The prediction still uses placeholder stats
def get_team_data(team_name):
    logo_url = MOCK_TEAM_LOGOS.get(team_name, 'https://placehold.co/100x100/eeeeee/333333?text=Error')
    return {'shots': 12, 'shots_on_target': 5, 'logo_url': logo_url}

@app.route('/')
def home():
    return render_template('index.html', teams=DISPLAY_TEAMS)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    home_team, away_team = data['home_team'], data['away_team']
    home_data = get_team_data(home_team)
    away_data = get_team_data(away_team)
    
    features_df = pd.DataFrame([[
        home_data['shots'], away_data['shots'],
        home_data['shots_on_target'], away_data['shots_on_target']
    ]], columns=['HS', 'AS', 'HST', 'AST'])
    
    prediction_code = model.predict(features_df)[0]
    result_map = {'H': f"{home_team} Wins", 'A': f"{away_team} Wins", 'D': "It's a Draw"}
    prediction_text = result_map.get(prediction_code, "Prediction unclear")

    return jsonify({
        'prediction': prediction_text,
        'home_logo': home_data['logo_url'],
        'away_logo': away_data['logo_url']
    })

# --- Route to get the league table from football-data.org ---
@app.route('/league-table')
def get_league_table():
    headers = {'X-Auth-Token': API_KEY}
    try:
        response = requests.get(API_URL + f"competitions/{PREMIER_LEAGUE_CODE}/standings", headers=headers)
        response.raise_for_status()
        data = response.json()
        
        # The data structure is different, so we extract the table
        standings = data.get('standings', [{}])[0].get('table', [])
        return jsonify(standings)
    except Exception as e:
        print(f"!!! LEAGUE TABLE API ERROR: {e}")
        return jsonify({"error": "Could not fetch league table"}), 500

if __name__ == '__main__':
    app.run(debug=True)

