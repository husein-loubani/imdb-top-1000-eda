import builtins
from IPython.display import display, Markdown
from functools import wraps
from typing import Optional, Callable
import numpy as np
import pandas as pd
import inspect
from checker import exercise_checker
import matplotlib.pyplot as plt


success_imgs = [
    "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExcnFtejM1YXV3c2JneHRwdWNjbjl5N3dhcjgxZ2l5ZHk1dG95NnBoNyZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/lvOnlEYunAwOkHjgmU/giphy.gif",
    "https://media.giphy.com/media/v1.Y2lkPTc5MGI3NjExYWhzeGI3bWxnNXFldnRtcGZzenVpYnBoZWFhYWtybjI0bHR1dzVwbSZlcD12MV9naWZzX3NlYXJjaCZjdD1n/ZdUnQS4AXEl1AERdil/giphy.gif",
    "https://media0.giphy.com/media/v1.Y2lkPTc5MGI3NjExNHA5eTF6MnR6M3YyYmx2MmdsNGZlb2FseGdhaDdtZmZqZHV0bjNsaCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/zINs6k7lwfawSbLOIc/giphy.gif",
    "https://media1.giphy.com/media/v1.Y2lkPTc5MGI3NjExMjIzdjQyMDVydWNtY252bGpzaGk2anBobzlrNjljNHp3cGY5cnAwdyZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/s2qXK8wAvkHTO/giphy.gif",
    "https://media4.giphy.com/media/v1.Y2lkPTc5MGI3NjExeDJsYXN5NHZzNHFpbnJiNGd0ZHYxeXR3cnMyYWlqY2Z2YmFqcGZ6NCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/j6fJVLOaJRLrQv2CiL/giphy.gif",
]


@exercise_checker(
    hint="try to import the pandas library and give it a *well known* two-letter alias. Before import it into this notebook you need to install it into the current environment",
    check_NAs=False,
)
def q0(pandas, pd, pandas_version):
    assert (
        pd is not None
    ), "pandas is not imported, or is imported incorrectly (remember: use the standard two-letter alias)"
    assert (
        pandas is None
    ), "you imported pandas twice, once with alias, once without an alias. standard convention is to import it only once, using a well known two letter alias"


@exercise_checker(
    hint="Use pd.Series() with the data and index parameters to create a Series with the specified index labels"
)
def q1(result1):
    expected = pd.Series([10, 20, 30, 40, 50], index=['a', 'b', 'c', 'd', 'e'])
    assert isinstance(result1, pd.Series), "result1 should be a pandas Series"
    pd.testing.assert_series_equal(result1, expected, check_dtype=False)


@exercise_checker(
    hint="Use pd.DataFrame() with the dictionary data to create a DataFrame"
)
def q2(result2):
    expected = pd.DataFrame({
        'name': ['John', 'Anna', 'Peter'],
        'age': [28, 22, 35],
        'city': ['New York', 'Paris', 'London']
    })
    assert isinstance(result2, pd.DataFrame), "result2 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result2, expected, check_dtype=False, check_exact=False)


@exercise_checker(
    hint="Use square bracket notation with the column name to select a single column"
)
def q3(result3):
    expected = pd.Series(['John', 'Anna', 'Peter'], name='name')
    assert isinstance(result3, pd.Series), "result3 should be a pandas Series"
    pd.testing.assert_series_equal(result3, expected, check_dtype=False)


@exercise_checker(
    hint="Use boolean indexing with the condition result2['age'] > 25"
)
def q4(result4):
    expected = pd.DataFrame({
        'name': ['John', 'Peter'],
        'age': [28, 35],
        'city': ['New York', 'London']
    })
    assert isinstance(result4, pd.DataFrame), "result4 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result4.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False, check_exact=False)


@exercise_checker(
    hint="Use square bracket notation to add a new column to the DataFrame",
    success_img=success_imgs[4]
)
def q5(result5):
    expected = pd.DataFrame({
        'name': ['John', 'Anna', 'Peter'],
        'age': [28, 22, 35],
        'city': ['New York', 'Paris', 'London'],
        'country': ['USA', 'France', 'UK']
    })
    assert isinstance(result5, pd.DataFrame), "result5 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result5, expected, check_dtype=False, check_exact=False)


@exercise_checker(
    hint="Use fillna() method to replace missing values with 0"
)
def q6(result6):
    expected = pd.DataFrame({
        'A': [1, 0, 3, 0, 5],
        'B': [0, 2, 3, 0, 6],
        'C': [1, 2, 0, 4, 5]
    })
    assert isinstance(result6, pd.DataFrame), "result6 should be a pandas DataFrame"
    
    # Debugging: Print the actual result
    print("Actual result6:\n", result6)
    
    pd.testing.assert_frame_equal(result6, expected, check_dtype=False, check_exact=False)


@exercise_checker(
    hint="Use sort_values() method with ascending=False parameter"
)
def q7(result7):
    expected = pd.DataFrame({
        'name': ['Peter', 'John', 'Anna'],
        'age': [35, 28, 22],
        'city': ['London', 'New York', 'Paris'],
        'country': ['UK', 'USA', 'France']
    })
    assert isinstance(result7, pd.DataFrame), "result7 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result7.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False)


@exercise_checker(
    hint="Use groupby() and mean() methods to calculate average sales by category"
)
def q8(result8):
    expected = pd.Series({
        'A': 143.333333,
        'B': 225.000000,
        'C': 300.000000
    }, name='sales')
    expected.index.name = "category" 
    assert isinstance(result8, pd.Series), "result8 should be a pandas Series"
    pd.testing.assert_series_equal(result8, expected, check_dtype=False)


@exercise_checker(
    hint="Use pd.merge() with the on parameter to join the DataFrames"
)
def q9(result9):
    expected = pd.DataFrame({
        'id': [1, 2, 3, 4],
        'name': ['John', 'Anna', 'Peter', 'Linda'],
        'salary': [50000, 60000, 45000, 70000]
    })
    assert isinstance(result9, pd.DataFrame), "result9 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result9, expected, check_dtype=False)


@exercise_checker(
    hint="Use pd.melt() with id_vars, var_name, and value_name parameters",
    success_img=success_imgs[1]
)
def q10(result10):
    expected = pd.DataFrame({
        'name': ['John', 'Anna', 'John', 'Anna', 'John', 'Anna'],
        'subject': ['math', 'math', 'science', 'science', 'history', 'history'],
        'score': [90, 85, 88, 92, 85, 89]
    })
    assert isinstance(result10, pd.DataFrame), "result10 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result10.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False)


@exercise_checker(
    hint="Use set_index() to set the date column as index and resample() with 'M' frequency"
)
def q11(result11):
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
    df = pd.DataFrame({'date': dates, 'value': range(len(dates))})
    df.set_index('date', inplace=True)
    expected = df.resample('M').mean()
    assert isinstance(result11, pd.DataFrame), "result11 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result11.reset_index(drop=True), expected.reset_index(drop=True), check_dtype=False)


@exercise_checker(
    hint="Create a pivot table from sales data"
)
def q12(result12):
    expected = pd.DataFrame({
        'A': [100, 120],
        'B': [200, 210]
    }, index=pd.Index(['2023-01-01', '2023-01-02'], name='date'))
    
    # Set the columns name to match the actual output
    expected.columns.name = 'product'  # Set the columns name to 'product'
    
    assert isinstance(result12, pd.DataFrame), "result12 should be a pandas DataFrame"
    pd.testing.assert_frame_equal(result12, expected, check_dtype=False)


@exercise_checker(
    hint="Create a DataFrame with sample e-commerce data"
)
def q13(df_orders, result13):
    expected = [9.0,
                32.0,
                15.0,
                76.5,
                23.75,
                80.0,
                31.5,
                40.0,
                90.0,
                51.0,
                9.0,
                32.0,
                15.0,
                76.5,
                23.75,
                80.0,
                31.5,
                40.0,
                90.0,
                51.0,
                9.0,
                32.0,
                15.0,
                76.5,
                23.75,
                80.0,
                31.5,
                40.0,
                90.0,
                51.0]
    pd.testing.assert_series_equal(result13['total_sales'], pd.Series(expected, name='total_sales'), check_dtype=False)


@exercise_checker(
    hint="Calculate total sales for each order"
)
def q14(df_orders, result14):
    expected = df_orders[['order_id', 'total_sales']]
    pd.testing.assert_frame_equal(result14.reset_index(drop=True), expected.reset_index(drop=True))


@exercise_checker(
    hint="Group by customer and calculate total spending",
    success_img=success_imgs[2]
)
def q15(df_orders, result15):
    expected = df_orders.groupby('customer_id')['total_sales'].sum().reset_index()
    expected.columns = ['customer_id', 'total_spent']
    pd.testing.assert_frame_equal(result15.reset_index(drop=True), expected.reset_index(drop=True))


@exercise_checker(
    hint="Find the top 5 customers based on total spending"
)
def q16(df_orders, result16):
    expected = df_orders.groupby('customer_id')['total_sales'].sum().nlargest(5).reset_index()
    expected.columns = ['customer_id', 'total_spent']
    pd.testing.assert_frame_equal(result16.reset_index(drop=True), expected.reset_index(drop=True))


@exercise_checker(
    hint="Calculate total sales by product category"
)
def q17(df_orders, result17):
    expected = df_orders.groupby('category')['total_sales'].sum().reset_index()
    pd.testing.assert_frame_equal(result17.reset_index(drop=True), expected.reset_index(drop=True))


@exercise_checker(
    hint="Calculate total sales for each day"
)
def q18(df_orders, result18):
    expected = df_orders.groupby('order_date')['total_sales'].sum().reset_index()
    pd.testing.assert_frame_equal(result18.reset_index(drop=True), expected.reset_index(drop=True))


@exercise_checker(
    hint="Calculate the average order value",
    success_img=success_imgs[3]
)
def q19(df_orders, result19):
    expected = df_orders['total_sales'].mean()
    assert result19 == expected, "Average order value is incorrect"


@exercise_checker(
    hint="Create a line plot of monthly sales trends"
)
def q20(df_orders, result20):
    assert isinstance(result20, plt.Figure), "result20 should be a matplotlib figure"

