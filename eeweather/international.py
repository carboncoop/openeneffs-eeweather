#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""

   Copyright 2018 Open Energy Efficiency, Inc.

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

__all__ = ("get_weather_intl")

import datetime
import tempfile

import cdsapi
import numpy as np
import pandas as pd
import xarray as xr
from geopy.geocoders import Nominatim

month_day_dict = {
    "01": 31,
    "02": 28,
    "03": 31,
    "04": 30,
    "05": 31,
    "06": 30,
    "07": 31,
    "08": 31,
    "09": 30,
    "10": 31,
    "12": 30,
    "11": 31,
}
all_months = [str(n).rjust(2, "0") for n in range(1, 13)]

all_days = [str(n).rjust(2, "0") for n in range(1, 32)]

# get all full months for api input
latest_months = []
latest_days = []

c = cdsapi.Client()


# function for api request
def call_ecmwf_API(year, months, days, filename, area):
    times = []
    for hour in range(24):
        times.append('{:02d}:00'.format(hour))

    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "format": "grib",
            "variable": "2m_temperature",
            "year": year,
            "month": months,
            "day": days,
            "time": times,
            "area": area,
        },
        filename,
    )


def _get_weather_xr(ds, location):
    lat = location["lat"]
    lon = location["lon"]

    temp = xr.DataArray.to_numpy(
        ds.sel(latitude=lat, method="nearest").sel(longitude=lon, method="nearest").t2m
    )

    temp = np.subtract(temp, 273.15)
    temp_df = pd.DataFrame(
        temp,
        columns=["temp"],
        index=list(xr.DataArray.to_numpy(ds.time)),
    )
    temp_df.index.name = "Datetime"
    return temp_df


# weather.to_csv("Weather/" + "weather" + str(mpan) + ".csv")
def get_weather_intl(areacode, 
                     start_date, 
                     end_date
                     ):
    """ Download hourly 2m temperature data from the European Centre for Medium-range Weather Forecasts (ECMWF)'s via
    its Climate Data Store (CDS) API for anywhere in the world. CDS provides temperature data from 1959 to five days
    prior to any given request.
    
    This API call provides access to a broader range of temperature data than USAF/IECC/ISD data as provided elsewhere 
    in EEWeather but performs more slowly. USAF/IECC/ISD weather calls should be utilised where possible, principally in 
    the United States where relevant weather stations can be found. If the distance between the relevant site(s) and a
    United States weather station is excessively large to undertake meaningful analysis, the CDS API should be used.

    The CDS API is subject to API rate limits, available at: https://cds.climate.copernicus.eu/live/limits. The relevant
    call is the 'online CDS data' as phrased.

    All data generated using Copernicus Climate Change Service information 2022 (or current year) as applicable in the 
    CDS licence: https://cds.climate.copernicus.eu/cdsapp/#!/terms/licence-to-use-copernicus-products. While this data
    is free to use, distribute and adapt, the data is and will remain the property of the European Union. All
    reproductions/adaptations of this data should comply with the Copernicus terms of use, including attributing the
    Copernicus programme and the European Union as required.

    This function also makes use of the Nominatim package, available at: https://nominatim.org/. Nominatim converts any
    postcode/zipcode to global latitude/longitude co-ordinates to facilitate weather calls via the CDS API. Nominatim
    best practice requires that API calls do not exceed an absolute maximum of 1 per second.

    Use of Nominatim is governed by the OSMF Terms of Use, available at:
    https://wiki.osmfoundation.org/wiki/Terms_of_Use.


    Parameters
    ----------
    areacode : :any:`str`
        The postcode/zipcode relevant to a given site. For example:
            'SW1A 2DX' for Trafalgar Square, London, UK;
            '10117 Berlin' for Brandenburger Tor, Berlin, Germany;
            'NY 10036' for Times Square, New York, USA.
    start_date : :any: 'pandas.Datetime.datetime'
        The start date and time for the requested temperature series.
    end_date : :any: 'pandas.Datetime.datetime'
        The end date and time for the requested temperature series.

    Returns
    -------
    weather : :any: 'pandas.DataFrame'
        A qualified weather station. ``None`` if no station meets criteria.

    """

    weather = None
    # get bounding box for location
    locator = Nominatim(user_agent="untitled")
    location = locator.geocode(areacode)
    location = location.raw
    geolocation = location["boundingbox"]
    area = [geolocation[0], geolocation[2], geolocation[1], geolocation[3]]
    print(area)

    # get previous year as well as the latest completed month for full data
    current_datetime = datetime.datetime.now()

    # check if current date is equal 5
    if int(current_datetime.strftime("%d")) == 5:
        for i in range(1, int(current_datetime.strftime("%m"))):
            if i < 10:
                i = "0" + str(i)
            latest_months.append(str(i))

    if int(current_datetime.strftime("%d")) > 5:
        for i in range(1, int(current_datetime.strftime("%m"))):
            if i < 10:
                i = "0" + str(i)
            latest_months.append(str(i))

        for i in range(
            1, int(current_datetime.strftime("%d")) - 5
        ):  # have to remove the 6 most recent days due to restrictions
            if i < 10:
                i = "0" + str(i)
            latest_days.append(str(i))

    if int(current_datetime.strftime("%d")) < 5:
        diff = 5 - int(current_datetime.strftime("%d"))
        current_day_available = month_day_dict[current_datetime.strftime("%m")] - diff
        for i in range(1, int(current_datetime.strftime("%m")) - 1):
            if i < 10:
                i = "0" + str(i)
            latest_months.append(str(i))

        for i in range(
            1, current_day_available
        ):  # have to remove the 6 most recent days due to restrictions
            if i < 10:
                i = "0" + str(i)
            latest_days.append(str(i))
    # start date and end date are previous years and not the current year
    if (
        start_date.year != current_datetime.year
        and end_date.year != current_datetime.year
    ):
        with tempfile.TemporaryDirectory() as td:
            for year in range(start_date.year, end_date.year + 1):
                filename = f"{td}/{year}.grib"
                call_ecmwf_API(year, all_months, all_days, filename, area)
                ds = xr.open_dataset(filename, engine="cfgrib")
                timeseries_year_df = _get_weather_xr(ds, location)

                del filename
                del ds

                if weather is None:
                    weather = timeseries_year_df
                else:
                    weather = pd.concat([weather, timeseries_year_df], axis=0)
    # start date is a previous year and end date the current year
    if (
        start_date.year != current_datetime.year
        and end_date.year == current_datetime.year
    ):
        with tempfile.TemporaryDirectory() as td:
            for year in range(start_date.year, end_date.year + 1):
                if year != end_date.year:
                    filename = f"{td}/{year}.grib"
                    call_ecmwf_API(year, all_months, all_days, filename, area)
                    ds = xr.open_dataset(filename, engine="cfgrib")
                    timeseries_year_df = _get_weather_xr(ds, location)

                    del filename
                    del ds
                    del timeseries_year

                    if weather is None:
                        weather = timeseries_year_df
                        del timeseries_year_df
                    else:
                        weather = pd.concat([weather, timeseries_year_df], axis=0)
                        del timeseries_year_df
                else:
                    current_year = str(end_date.year)
                    current_year_filename = f"{td}/{current_year}.grib"
                    latest_month_available = str(
                        int(current_datetime.strftime("%m")) - 1
                    )
                    latest_month_available = str(
                        int(current_datetime.strftime("%m")) - 1
                    )
                    current_month_filename = (
                        f"{td}/{current_year}_{latest_month_available}.grib"
                    )

                    call_ecmwf_API(
                        current_year,
                        latest_months,
                        all_days,
                        current_year_filename,
                        area,
                    )

                    call_ecmwf_API(
                        current_year,
                        latest_month_available,
                        latest_days,
                        current_month_filename,
                        area,
                    )

                    current_ds = xr.open_dataset(current_year_filename, engine="cfgrib")
                    timeseries_current_year_df = _get_weather_xr(current_ds, location)

                    current_month_ds = xr.open_dataset(
                        current_month_filename, engine="cfgrib"
                    )
                    timeseries_current_month_df = _get_weather_xr(
                        current_month_ds, location
                    )

                    weather = pd.concat([weather, timeseries_current_year_df], axis=0)
                    weather = pd.concat([weather, timeseries_current_month_df], axis=0)

                    del latest_month_available
                    del current_year
                    del current_year_filename
                    del current_month_filename
                    del current_ds
                    del current_month_ds
                    del timeseries_current_year_df
                    del timeseries_current_month_df

    # both start and end dates are during current year
    if (
        start_date.year == current_datetime.year
        and end_date.year == current_datetime.year
    ):
        with tempfile.TemporaryDirectory() as td:
            current_year = str(end_date.year)
            current_year_filename = f"{td}/{current_year}.grib"
            latest_month_available = str(int(current_datetime.strftime("%m")) - 1)

            call_ecmwf_API(
                current_year, latest_months, all_days, current_year_filename, area
            )
            current_ds = xr.open_dataset(current_year_filename, engine="cfgrib")
            timeseries_current_year_df = _get_weather_xr(current_ds, location)
            del current_year_filename
            del current_ds
            del timeseries_current_year

            weather = timeseries_current_year_df
            del timeseries_current_year_df

            latest_month_available = str(int(current_datetime.strftime("%m")) - 1)
            current_month_filename = (
                f"{td}/{current_year}_{latest_month_available}.grib"
            )

            call_ecmwf_API(
                current_year,
                latest_month_available,
                latest_days,
                current_month_filename,
                area,
            )
            current_ds = xr.open_dataset(current_month_filename, engine="cfgrib")
            timeseries_current_year_df = _get_weather_xr(current_ds, location)

            del latest_month_available
            del current_month_filename
            del current_ds
            del timeseries_current_year

            weather = pd.concat([weather, timeseries_current_year_df], axis=0)
            del timeseries_current_year_df

    return weather