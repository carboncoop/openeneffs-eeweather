#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

"""
import eeweather
from eeweather.international import *
import pandas as pd



def test_get_lat_long():
    locations = [
        {"postal_code": "1432 Stockholm", "location": "Stockholm, Sweden", "latitude": 59.3293, "longitude": 18.0686},
        {"postal_code": "04107 Leipzig", "location": "Leipzig, Germany", "latitude": 51.3396, "longitude": 12.3731},
        {"postal_code": "10019 New York", "location": "New York, NY, USA", "latitude": 40.7640, "longitude": -73.9850},
        {"postal_code": "12459 Berlin", "location": "Berlin, Germany", "latitude": 52.5076, "longitude": 13.1450},
        {"postal_code": "75001 Paris", "location": "Paris, France", "latitude": 48.8588, "longitude": 2.3470},
        {"postal_code": "20148 Milan", "location": "Milan, Italy", "latitude": 45.4654, "longitude": 9.1859},
        {"postal_code": "80805 Munich", "location": "Munich, Germany", "latitude": 48.1351, "longitude": 11.5820},
        {"postal_code": "SW1A 1AA London", "location": "London, UK", "latitude": 51.5074, "longitude": -0.1278},
        {'postal_code': '8010 Graz', 'location': 'Graz, Austria', 'latitude': 47.06892, 'longitude': 15.43934},
        {'postal_code': '1040 Vienna', 'location': 'Vienna, Austria', 'latitude': 48.20817, 'longitude': 16.37381},
        {'postal_code': '1080 Brussels', 'location': 'Brussels, Belgium', 'latitude': 50.84665, 'longitude': 4.35247},
        {'postal_code': '4000 Liège', 'location': 'Liège, Belgium', 'latitude': 50.63372, 'longitude': 5.56774},
        {'postal_code': '150-0021 Shibuya', 'location': 'Shibuya, Tokyo, Japan', 'latitude': 35.658034,
         'longitude': 139.701636},
        {'postal_code': '112-0011 Bunkyo', 'location': 'Bunkyo, Tokyo, Japan', 'latitude': 35.7090259,
         'longitude': 139.7514074},
        {'postal_code': '110002 Delhi', 'location': 'Delhi, India', 'latitude': 28.613939, 'longitude': 77.20902},
        {'postal_code': '104 Taipei', 'location': 'Taipei, Taiwan', 'latitude': 25.032969, 'longitude': 121.565418},
        {'postal_code': '184001 Dar es Salaam', 'location': 'Dar es Salaam, Tanzania', 'latitude': -6.792354,
         'longitude': 39.208328},
        {'postal_code': '08003 Barcelona', 'location': 'Barcelona, Spain', 'latitude': 41.385064,
         'longitude': 2.173403},
        {'postal_code': '00184 Rome', 'location': 'Rome, Italy', 'latitude': 41.902783, 'longitude': 12.496366},
        {'postal_code': '2300 Copenhagen', 'location': 'Copenhagen, Denmark', 'latitude': 55.676097,
         'longitude': 12.568337},
        {'postal_code': '114 28 Stockholm', 'location': 'Stockholm, Sweden', 'latitude': 59.329323,
         'longitude': 18.068580},
        {'postal_code': '0161 Oslo', 'location': 'Oslo, Norway', 'latitude': 59.913869, 'longitude': 10.752245},
        {'postal_code': '00100 Helsinki', 'location': 'Helsinki, Finland', 'latitude': 60.169856,
         'longitude': 24.938379},
        {'postal_code': '1150-039 Lisbon', 'location': 'Lisbon, Portugal', 'latitude': 38.736946,
         'longitude': -9.142685},
        {'postal_code': '11528 Athens', 'location': 'Athens, Greece', 'latitude': 37.98381, 'longitude': 23.727539},
    ]
    df = pd.DataFrame(locations)
    postcodes = df['postal_code'].to_list()
    latitude_ref = df['latitude'].to_list()
    longitude_ref = df['longitude'].to_list()
    for postcode, latitude, longitude in zip(postcodes, latitude_ref, longitude_ref):
        latitude_test, longitude_test = eeweather.get_lat_long(postcode)
        assert isinstance(latitude_test, float)
        assert isinstance(longitude_test, float)
        assert latitude_test - 1 < latitude < latitude_test + 1
        assert longitude_test - 1 < longitude < longitude_test + 1