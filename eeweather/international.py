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
import time
import eemeter
import logging

__all__ = (
    "get_weather_intl",
    "get_lat_long",
    "get_weather_intervals_for_similar_sites",
)

# function for api request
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
        ds.sel(latitude=latitude, method="nearest")
        .sel(longitude=longitude, method="nearest")
        .t2m
    )

    temp = np.subtract(temp, 273.15)
    temp_df = pd.DataFrame(
        temp,
        columns=["temp"],
        index=list(xr.DataArray.to_numpy(ds.time)),
    )
    temp_df.index.name = "Datetime"
    return temp_df


def get_lat_long(areacode):
    """Derive the latitude/longitude co-ordinates of a given areacode (postcode/zipcode).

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
    latitude : :any: 'float' between -180 and +180
        The actual latitude of the site concerned.
    longitude : :any: 'float' between -90 and +90
        The actual longitude of the site concerned.
    """

    try:
        # get bounding box for location
        locator = Nominatim(user_agent="untitled")
        location = locator.geocode(areacode)
        location = location.raw
        latitude = float(location["lat"])
        longitude = float(location["lon"])
        return latitude, longitude
    except Exception as e:
        raise Exception("Exception raised by Nomination, likely due to invalid"
                        " areacode. Try with different areacode format or "
                        "specify lat/long values in get_weather_intl manually.")

def get_weather_intervals_for_similar_sites(df):
    """A function to identify unique co-ordinates across a DataFrame of sites
    and weather requirements, and to return a DataFrame with the maximum
    intervals required for each site. This function primarily exists to
    improve performance of the CDS API, used in EEWeather international.
    Instead of duplicating time-consuming weather calls for similar sites,
    this function instead identifies similar sites so that fewer calls can be
    made to the CDS API to return the same results.

    Parameters
    ----------
    df : : pandas 'DataFrame'
        Any pandas.DataFrame comprising energy consumption metadata arranged
        according to the following categories:
        - start_date: any 'datetime' corresponding to the beginning of each
        site's weather call interval. For CalTRACK, this is likely to
        correspond to the first meter recording.
        - end_date: any 'datetime' corresponding to the end of each
        site's weather call interval. For CalTRACK, this is likely to
        correspond to the last meter recording.
        - latitude: any 'float' corresponding to the latitude of the relevant
         site.
        - longitude: any 'float' corresponding to the latitude of the relevant
         site.

    Returns
    -------
    df_collated : : any: 'pandas.DataFrame'.
        A maximum-interval dataframe with start_date, end_date, latitude and
        longitude for each unique site across a geographically distributed
        portfolio of sites.
    """

    df_start_sort = (
        df.sort_values(by="start_date")
        .drop_duplicates(["latitude", "longitude"], keep="first")
        .sort_values(by=["latitude", "longitude"])
    )
    df_end_sort = (
        df.sort_values(by="end_date")
        .drop_duplicates(["latitude", "longitude"], keep="last")
        .sort_values(by=["latitude", "longitude"])
    )
    df_collated = pd.DataFrame(
        {
            "start_date": list(df_start_sort["start_date"]),
            "end_date": list(df_end_sort["end_date"]),
            "latitude": df_start_sort["latitude"],
            "longitude": df_start_sort["longitude"],
        }
    )
    return df_collated


def get_weather_intl(
    start_date,
    end_date,
    latitude=None,
    longitude=None,
    areacode: str = None,
    tz="UTC",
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

    get_weather_intl takes either areacode or lat/long values as site
    specifiers. If both areacode and lat/long are specified, lat/long takes precedence.


    Parameters
    ----------
    start_date : :any: 'pandas.Datetime.datetime'
        The start date and time for the requested temperature series.
    end_date : :any: 'pandas.Datetime.datetime'
        The end date and time for the requested temperature series.
    latitude : :any: 'float' between -180 to +180, optional
        The actual latitude of the site concerned.
    longitude : :any: 'float' between -90 to +90, optional
        The actual longitude of the site concerned.
    areacode : :any:`str`, optional
        The postcode/zipcode relevant to a given site. For example:
        'SW1A 2DX' for Trafalgar Square, London, UK;
        '10117 Berlin' for Brandenburger Tor, Berlin, Germany;
        'NY 10036' for Times Square, New York, USA.
    tz : : any valid timezone 'str'
        The timezone associated with the given site. If timezone-naive, function will localise to 'UTC' as
        default.

    Returns
    -------
    weather : :any: 'pandas.DataFrame'
        Hourly deg C temperature data for the specified location in ascending order.

    """

    if areacode is not None and latitude is not None and longitude is not None:
        logging.info("Both areacode and lat/long values provided. Lat/long take precedence, areacode deleted.")
        areacode=None

    if areacode is not None and latitude is None and longitude is None:
        latitude, longitude = get_lat_long(areacode)

    else:
        raise ValueError(
            "Areacode cannot be None while either one or both of latitude and longitude are also None. Enter either areacode or both latitude and longitude values."
        )
    # rounding lat & long to nearest 0.25 decimal degree (corresponding to CDS precision)
    def round_quarter(x: float):
        quarter = round(x * 4) / 4
        return quarter

    latitude = round_quarter(latitude)
    longitude = round_quarter(longitude)

    bounding_box = [
        latitude + 0.01,
        longitude - 0.01,
        latitude - 0.01,
        longitude + 0.01,
    ]

    end_date = min(
        end_date.replace(tzinfo=None), datetime.now() - relativedelta(days=6)
    )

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
                    print("Getting start year data (remaining months)...")
                    remaining_months = first_months[1:]
                    for month in remaining_months:
                        interim_month_filename = f"{td}/{year}-{month}.grib"
                        call_ecmwf_api(
                            start_year,
                            month,
                            all_days,
                            interim_month_filename,
                            bounding_box,
                        )

                        interim_month_ds = xr.open_dataset(
                            interim_month_filename, engine="cfgrib"
                        )
                        timeseries_interim_month_df = _get_weather_xr(
                            interim_month_ds, latitude, longitude
                        )
                        if month == first_months[1]:
                            weather = pd.concat(
                                [
                                    timeseries_start_month_df,
                                    timeseries_interim_month_df,
                                ],
                                axis=0,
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
                    for month in all_months:
                        filename = f"{td}/{year}-{month}.grib"
                        call_ecmwf_api(
                            year, month, all_days, filename, bounding_box
                        )
                        ds = xr.open_dataset(filename, engine="cfgrib")
                        timeseries_month_df = _get_weather_xr(
                            ds, latitude, longitude
                        )
                        del ds

                        if weather is None:
                            weather = timeseries_month_df
                            del timeseries_month_df
                        else:
                            weather = pd.concat(
                                [weather, timeseries_month_df], axis=0
                            )
                            del timeseries_month_df
                else:
                    end_year_filename = f"{td}/{end_year}.grib"
                    latest_month_available = str(end_date.month)
                    end_month_filename = (
                        f"{td}/{end_year}_{latest_month_available}.grib"
                    )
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

                            end_ds = xr.open_dataset(
                                interim_month_filename, engine="cfgrib"
                            )
                            timeseries_interim_month_df = _get_weather_xr(
                                end_ds, latitude, longitude
                            )
                            weather = pd.concat(
                                [weather, timeseries_interim_month_df], axis=0
                            )

                            del end_ds
                            del timeseries_interim_month_df
                    print("Getting end year data (current month)...")
                    call_ecmwf_api(
                        end_year,
                        latest_month_available,
                        latest_days,
                        end_month_filename,
                        bounding_box,
                    )

                    end_month_ds = xr.open_dataset(end_month_filename, engine="cfgrib")
                    timeseries_end_month_df = _get_weather_xr(
                        end_month_ds, latitude, longitude
                    )

                    weather = pd.concat([weather, timeseries_end_month_df], axis=0)

                    del end_month_ds
                    del timeseries_end_month_df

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
                    if int(interim_months[-1]) == end_date.month - 1:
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
                    timeseries_end_month_df = _get_weather_xr(
                        end_month_ds, latitude, longitude
                    )

                    weather = pd.concat([weather, timeseries_end_month_df], axis=0)

                    del end_month_ds
                    del timeseries_end_month_df

    weather = eemeter.format_temperature_data_for_eemeter_hourly(weather, tz)
    weather = weather.squeeze()

    return weather