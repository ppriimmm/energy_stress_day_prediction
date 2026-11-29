import requests
import pandas as pd


url = 'http://localhost:9696/predict'

with open('demanddataupdate_2026.csv', 'rb') as f:
    response = requests.post(url, files={'file': f})

result = response.json()
print(response.status_code)
print(response.text[:2000])

if result['prediction'][-1] == 1:
    print('today is a stress day')
else:
    print('normal')