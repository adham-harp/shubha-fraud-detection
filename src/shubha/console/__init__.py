"""The analyst console: pages for the fraud analyst (alert queue and decisions).

It is a separate Flask app from the scoring API. It reads the database read-only to show alerts and saves a
decision by calling the API's POST /decisions with the API key, which stays on the server. It never imports the model.
"""
