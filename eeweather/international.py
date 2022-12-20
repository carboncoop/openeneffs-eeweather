import threading

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
import xarray as xr
import cdsapi
import ecmwflibs
import eccodes
import cfgrib
import zarr
from datetime import datetime
import pytz
from geopy.geocoders import Nominatim
import tempfile
import calendar
import multiprocessing
import time

__all__ = ("get_weather_intl",
           "get_bounding_box")

# function for api request
import eemeter


def call_ecmwf_api(year, months, days, filename, area):
    times = ["{:02d}:00".format(hour) for hour in range(24)]

    c = cdsapi.Client()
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


def _get_weather_xr(ds, latitude, longitude):
    temp = xr.DataArray.to_numpy(
        ds.sel(latitude=latitude, method="nearest").sel(longitude=longitude, method="nearest").t2m
    )

    temp = np.subtract(temp, 273.15)
    temp_df = pd.DataFrame(
        temp,
        columns=["temp"],
        index=list(xr.DataArray.to_numpy(ds.time)),
    )
    temp_df.index.name = "Datetime"
    return temp_df

def get_bounding_box(areacode):
    """Derive an area bounding box and latitude/longitude co-ordinates given an areacode (postcode/zipcode).

    This function makes use of the Nominatim package, available at: https://nominatim.org/. Nominatim converts any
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

    Returns
    -------
    bounding_box : :any: 'list'
        A bounding box of decimal degree co-ordinates [areacode-0.16N, areacode+0.16N, areacode-0.16W, areacode+0.16W]
    latitude : :any: 'float' between 0-180
        The actual latitude of the site concerned.
    longitude : :any: 'float' between 0-90
        The actual longitude of the site concerned.
    """

    # get bounding box for location
    locator = Nominatim(user_agent="untitled")
    location = locator.geocode(areacode)
    location = location.raw
    geolocation = location["boundingbox"]
    bounding_box = [geolocation[0], geolocation[2], geolocation[1], geolocation[3]]
    latitude = location["lat"]
    longitude = location["lon"]

    return bounding_box, latitude, longitude

site_list = []

def get_weather_intl(
        start_date,
        end_date,
        latitude=None,
        longitude=None,
        areacode: str = None,
        tz='UTC',
        number_of_sites:int = 1,
):
    """Download hourly 2m temperature data from the European Centre for Medium-range Weather Forecasts (ECMWF)'s via
    its Climate Data Store (CDS) API for anywhere in the world. CDS provides temperature data from 1959 to five days
    prior to any given request.

    This API call provides access to a broader range of temperature data than USAF/IECC/ISD data as provided elsewhere
    in EEWeather but performs more slowly. USAF/IECC/ISD weather calls should be utilised where possible, principally in
    the United States where relevant weather stations can be found. If the distance between the relevant site(s) and a
    United States weather station is excessively large to undertake meaningful analysis, the CDS API should be used.

    Note that get_weather_intl can call temperature data to a minimum interval of 1 day. This means that every call will
    return hourly temperature data for at least 24h for day(s) concerned, i.e. from 00:00:00 to 23:00:00. If the user
    requires temperature data only for a sub-section of a given day, df.loc[] should be used to sub-select temperature
    dataframes.

    The CDS API is subject to API rate limits, available at: https://cds.climate.copernicus.eu/live/limits. The relevant
    call is the 'online CDS data' as phrased.

    All data generated using Copernicus Climate Change Service information 2022 (or current year) as applicable in the
    CDS licence: https://cds.climate.copernicus.eu/cdsapp/#!/terms/licence-to-use-copernicus-products. While this data
    is free to use, distribute and adapt, the data is and will remain the property of the European Union. All
    reproductions/adaptations of this data should comply with the Copernicus terms of use, including attributing the
    Copernicus programme and the European Union as required.


    Parameters
    ----------
    start_date : :any: 'pandas.Datetime.datetime'
        The start date and time for the requested temperature series.
    end_date : :any: 'pandas.Datetime.datetime'
        The end date and time for the requested temperature series.
    latitude : :any: 'float' between 0-180, optional
        The actual latitude of the site concerned.
    longitude : :any: 'float' between 0-90, optional
        The actual longitude of the site concerned.
    areacode : :any:`str`, optional
        The postcode/zipcode relevant to a given site. For example:
        'SW1A 2DX' for Trafalgar Square, London, UK;
        '10117 Berlin' for Brandenburger Tor, Berlin, Germany;
        'NY 10036' for Times Square, New York, USA.
    tz : : any valid timezone 'str'
        The timezone associated with the given site. If timezone-naive, function will localise to 'UTC' as
        default.
    portfolio : : any 'bool'
        Whether or not weather data for a portfolio of sites is required. Defaults to 'False'.

    Returns
    -------
    weather : :any: 'pandas.DataFrame'
        Hourly deg C temperature data for the specified location in ascending order.

    """
    weather_list = []
    site_list = []
    site_list_range = list(range(0, number_of_sites, 1))

    if number_of_sites > 3: #adding heuristic for whether large/small portfolio
        portfolio=True
    else:
        portfolio=False

        #need to add something here to say 'if portfolio - then consider whether or not areas are the same'

    for site in site_list_range:
        site_list.append(site)

        if areacode is not None:
            bounding_box, latitude, longitude = get_bounding_box(areacode)

        elif areacode is None and latitude is None and longitude is None:
            raise ValueError('areacode cannot be None while latitude and longitude are also None. Enter either areacode or latitude and longitude values.')

        elif latitude is not None and longitude is not None:
            bounding_box =[
            latitude - 0.16,
            latitude + 0.16,
            longitude - 0.16,
            longitude + 0.16,
        ]

        end_date = min(end_date.replace(tzinfo=None), datetime.now() - relativedelta(days=6))
        all_months = [str(n).rjust(2, "0") for n in range(1, 13)]

        all_days = [str(n).rjust(2, "0") for n in range(1, 32)]

        # get all full months for api input
        first_months = []
        first_days = []
        latest_months = []
        latest_days = []

        weather = None

        # getting start dates months and days
        for i in range(int(start_date.month), 13):
            if i < 10:
                i = "0" + str(i)
            first_months.append(str(i))

        for i in range(
            int(start_date.day),
            int(calendar.monthrange(start_date.year, start_date.month)[1]) + 1,
        ):
            if i < 10:
                i = "0" + str(i)
            first_days.append(str(i))

        # getting end dates months and days
        for i in range(1, int(end_date.month)):
            if i < 10:
                i = "0" + str(i)
            latest_months.append(str(i))

        for i in range(1, int(end_date.day) + 1):
            if i < 10:
                i = "0" + str(i)
            latest_days.append(str(i))

        start_year = str(start_date.year)
        start_month = str(start_date.month)
        end_month = str(end_date.month)
        end_year = str(end_date.year)

        # start date year is less than end date year
        interim_years = []
        if start_date.year < end_date.year:
            with tempfile.TemporaryDirectory() as td:
                for year in range(start_date.year, end_date.year + 1):
                    if year == start_date.year:
                        print("Getting start year data (first month)...")
                        start_month_filename = f"{td}/{start_month}.grib"
                        start_year_filename = f"{td}/{start_year}.grib"
                        call_ecmwf_api(
                            start_year, first_months[0], first_days, start_month_filename, bounding_box
                        )
                        start_month_ds = xr.open_dataset(
                            start_month_filename, engine="cfgrib"
                        )
                        timeseries_start_month_df = _get_weather_xr(
                            start_month_ds, latitude, longitude
                        )
                        print("Getting start year data (remaining months)...")
                        remaining_months = first_months[1:]
                        if portfolio is False:
                            def get_start_year(
                                    start_year,
                                    remaining_months,
                                    all_days,
                                    start_year_filename,
                                    bounding_box
                            ):
                                call_ecmwf_api(
                                    start_year, remaining_months, all_days, start_year_filename, bounding_box
                                )

                                start_year_ds = xr.open_dataset(
                                    start_year_filename, engine="cfgrib"
                                )
                                timeseries_start_year_df = _get_weather_xr(start_year_ds, latitude, longitude)

                                weather = pd.concat(
                                    [timeseries_start_month_df, timeseries_start_year_df], axis=0
                                )
                                del start_month_ds
                                del timeseries_start_month_df
                                del start_year_ds
                                del timeseries_start_year_df
                                return weather

                            # timeout function
                            if __name__ == '__main__':
                                p = multiprocessing.Process(
                                    target=get_start_year,
                                    args=(
                                        start_year,
                                        remaining_months,
                                        all_days,
                                        start_year_filename,
                                        bounding_box
                                    )
                                )
                                p.start()
                                p.join(90)
                                if p.is_alive():
                                    portfolio = True

                        else:
                            for month in remaining_months:
                                interim_month_filename = f"{td}/{year}-{month}.grib"
                                call_ecmwf_api(
                                    start_year, month, all_days, interim_month_filename, bounding_box
                                )

                                interim_month_ds = xr.open_dataset(
                                    interim_month_filename, engine="cfgrib"
                                )
                                timeseries_interim_month_df = _get_weather_xr(
                                    interim_month_ds, latitude, longitude
                                )
                                if month == first_months[1]:
                                    weather = pd.concat(
                                        [timeseries_start_month_df, timeseries_interim_month_df], axis=0
                                    )
                                else:
                                    weather = pd.concat(
                                        [weather, timeseries_interim_month_df], axis=0
                                    )
                                del interim_month_ds
                                del timeseries_interim_month_df

                        print("Getting interim years data...")
                    elif year < end_date.year and year > start_date.year:
                        interim_years.append(str(year))
                        if portfolio is False:
                            if int(interim_years[-1]) == end_date.year - 1:
                                filename = f"{td}/{year}.grib"
                                def get_interim_year(
                                        interim_years,
                                        all_months,
                                        all_days,
                                        filename,
                                        bounding_box
                                ):
                                    call_ecmwf_api(interim_years, all_months, all_days, filename, bounding_box)
                                    ds = xr.open_dataset(filename, engine="cfgrib")
                                    timeseries_year_df = _get_weather_xr(ds, latitude, longitude)
                                    del ds
                                    return timeseries_year_df

                                # timeout function
                                if __name__ == '__main__':
                                    p = multiprocessing.Process(
                                        target=get_interim_year,
                                        args=(
                                            interim_years,
                                            all_months,
                                            all_days,
                                            filename,
                                            bounding_box
                                        )
                                    )
                                    p.start()
                                    p.join(90)
                                    if p.is_alive():
                                        portfolio = True

                                if weather is None:
                                    weather = timeseries_year_df
                                    del timeseries_year_df
                                else:
                                    weather = pd.concat([weather, timeseries_year_df], axis=0)
                                    del timeseries_year_df
                        else:
                            #CDS loses functionality when downloading multiple years in one go on for loops. Slower overall but less likely to fail.
                            for month in all_months:
                                filename = f"{td}/{year}-{month}.grib"
                                call_ecmwf_api(year, month, all_days, filename, bounding_box)
                                ds = xr.open_dataset(filename, engine="cfgrib")
                                timeseries_month_df = _get_weather_xr(ds, latitude, longitude)

                                del ds

                                if weather is None:
                                    weather = timeseries_month_df
                                    del timeseries_month_df
                                else:
                                    weather = pd.concat([weather, timeseries_month_df], axis=0)
                                    del timeseries_month_df

                    else:
                        end_year_filename = f"{td}/{end_year}.grib"
                        latest_month_available = str(end_date.month)
                        end_month_filename = (
                            f"{td}/{end_year}_{latest_month_available}.grib"
                        )
                        if portfolio is False:
                            if latest_month_available != "1":
                                print("Getting end year data (months to current)...")
                                def get_end_year_months_to_current(
                                        end_year,
                                        latest_months,
                                        all_days,
                                        end_year_filename,
                                        bounding_box,
                                ):
                                    call_ecmwf_api(
                                        end_year,
                                        latest_months,
                                        all_days,
                                        end_year_filename,
                                        bounding_box,
                                    )

                                    end_ds = xr.open_dataset(end_year_filename, engine="cfgrib")
                                    timeseries_end_year_df = _get_weather_xr(end_ds, latitude, longitude)
                                    weather = pd.concat([weather, timeseries_end_year_df], axis=0)

                                    del end_ds
                                    del timeseries_end_year_df
                                    return weather
                                # timeout function
                                if __name__ == '__main__':
                                    p = multiprocessing.Process(
                                        target=get_end_year_months_to_current,
                                        args=(
                                            end_year,
                                            latest_months,
                                            all_days,
                                            end_year_filename,
                                            bounding_box,
                                        )
                                    )
                                    p.start()
                                    p.join(90)
                                    if p.is_alive():
                                        portfolio = True
                                    else:
                                        print("Getting end year data (current month)...")
                                        call_ecmwf_api(
                                            end_year,
                                            latest_month_available,
                                            latest_days,
                                            end_month_filename,
                                            bounding_box,
                                        )

                                        end_month_ds = xr.open_dataset(end_month_filename, engine="cfgrib")
                                        timeseries_end_month_df = _get_weather_xr(end_month_ds, latitude, longitude)

                                        weather = pd.concat([weather, timeseries_end_month_df], axis=0)

                                        del end_month_ds
                                        del timeseries_end_month_df
                        else:
                            for month in latest_months:
                                interim_month_filename = f"{td}/{year}-{month}.grib"
                                if latest_month_available != "1":
                                    call_ecmwf_api(
                                        end_year,
                                        month,
                                        all_days,
                                        interim_month_filename,
                                        bounding_box,
                                    )

                                    end_ds = xr.open_dataset(interim_month_filename, engine="cfgrib")
                                    timeseries_interim_month_df = _get_weather_xr(end_ds, latitude, longitude)
                                    weather = pd.concat([weather, timeseries_interim_month_df], axis=0)

                                    del end_ds
                                    del timeseries_interim_month_df

        # both start and end dates are during same year
        interim_months = []
        if start_date.year == end_date.year:
            with tempfile.TemporaryDirectory() as td:
                for month in range(start_date.month, end_date.month + 1):
                    if month == start_date.month:
                        # if the start date and end date are in the same month of the same year
                        if start_date.month == end_date.month:
                            first_days = [x for x in latest_days if x in first_days]
                        start_month_filename = f"{td}/{start_month}.grib"
                        print("Getting first month data...")
                        call_ecmwf_api(
                            start_year,
                            first_months[0],
                            first_days,
                            start_month_filename,
                            bounding_box,
                        )

                        start_month_ds = xr.open_dataset(
                            start_month_filename, engine="cfgrib"
                        )
                        timeseries_start_month_df = _get_weather_xr(
                            start_month_ds, latitude, longitude
                        )

                        weather = timeseries_start_month_df

                        del start_month_ds
                        del timeseries_start_month_df

                    elif month < end_date.month and month > start_date.month:
                        interim_months.append(str(month))
                        if int(interim_months[-1]) == end_date.month -1:
                            print("Getting interim months data...")
                            filename = f"{td}/interim_months.grib"
                            call_ecmwf_api(
                                start_year, interim_months, all_days, filename, bounding_box
                            )
                            ds = xr.open_dataset(filename, engine="cfgrib")
                            timeseries_month_df = _get_weather_xr(ds, latitude, longitude)

                            del ds

                            weather = pd.concat([weather, timeseries_month_df], axis=0)
                            del timeseries_month_df

                    else:
                        end_month_filename = f"{td}/{end_month}.grib"
                        print("Getting last month data...")
                        call_ecmwf_api(
                            start_year,
                            end_month,
                            latest_days,
                            end_month_filename,
                            bounding_box,
                        )

                        end_month_ds = xr.open_dataset(end_month_filename, engine="cfgrib")
                        timeseries_end_month_df = _get_weather_xr(end_month_ds, latitude, longitude)

                        weather = pd.concat([weather, timeseries_end_month_df], axis=0)

                        del end_month_ds
                        del timeseries_end_month_df

        weather = eemeter.format_temperature_data_for_eemeter_hourly(weather, tz)
        weather = weather.squeeze()
        weather_list.append(weather)

    return weather_list