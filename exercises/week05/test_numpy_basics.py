import numpy as np

from numpy_basics import (
    adjust_brightness,
    crop,
    daily_energy_kwh,
    daily_peaks,
    daytime_slice,
    make_square_image,
    net_demand,
    peak_hour,
    to_kw_array,
)


def test_q1_to_kw_array():
    arr = to_kw_array([1, 2, 3])
    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float64
    assert arr.shape == (3,)
    assert arr.tolist() == [1.0, 2.0, 3.0]


def test_q2a_daily_energy_kwh():
    assert daily_energy_kwh(np.full(24, 100.0)) == 2400.0
    power = np.zeros(24)
    power[8:20] = 400.0  # 12 hours at 400 kW
    assert daily_energy_kwh(power) == 4800.0


def test_q2b_peak_hour():
    assert peak_hour(np.array([10, 50, 30])) == 1
    power = np.zeros(24)
    power[13] = 500
    power[18] = 500  # tie -> earliest
    assert peak_hour(power) == 13


def test_q3_daytime_slice():
    hours = np.arange(24)
    result = daytime_slice(hours)
    assert result.tolist() == list(range(8, 18))
    assert len(result) == 10


def test_q4_net_demand():
    demand = np.array([100.0, 100.0, 100.0])
    pv = np.array([0.0, 60.0, 150.0])
    assert net_demand(demand, pv).tolist() == [100.0, 40.0, 0.0]


def test_q4_net_demand_does_not_modify_inputs():
    demand = np.array([100.0, 50.0])
    pv = np.array([20.0, 80.0])
    net_demand(demand, pv)
    assert demand.tolist() == [100.0, 50.0]
    assert pv.tolist() == [20.0, 80.0]


def test_q5_daily_peaks():
    day1 = np.arange(24)          # peak 23
    day2 = np.full(24, 5)
    day2[10] = 99                 # peak 99
    power = np.concatenate([day1, day2])
    assert power.shape == (48,)
    assert daily_peaks(power).tolist() == [23, 99]


def test_q6_make_square_image():
    img = make_square_image(4, 2)
    assert img.dtype == np.uint8
    assert img.shape == (4, 4)
    expected = [
        [0, 0, 0, 0],
        [0, 255, 255, 0],
        [0, 255, 255, 0],
        [0, 0, 0, 0],
    ]
    assert img.tolist() == expected


def test_q6_make_square_image_counts():
    img = make_square_image(10, 4)
    assert (img == 255).sum() == 16
    assert img[3, 3] == 255 and img[6, 6] == 255
    assert img[2, 2] == 0 and img[7, 7] == 0


def test_q7_adjust_brightness_clips():
    img = np.array([[0, 100, 200, 250]], dtype=np.uint8)
    brighter = adjust_brightness(img, 100)
    assert brighter.dtype == np.uint8
    assert brighter.tolist() == [[100, 200, 255, 255]]
    darker = adjust_brightness(img, -150)
    assert darker.dtype == np.uint8
    assert darker.tolist() == [[0, 0, 50, 100]]


def test_q7_adjust_brightness_does_not_modify_input():
    img = np.array([[10, 20]], dtype=np.uint8)
    adjust_brightness(img, 50)
    assert img.tolist() == [[10, 20]]


def test_q8_crop():
    img = np.arange(25).reshape(5, 5)
    result = crop(img, 1, 2, 2, 3)
    assert result.shape == (2, 3)
    assert result.tolist() == [[7, 8, 9], [12, 13, 14]]
