from django.db import connection


def get_histogram(sql_query, field, fields, num_bins, min_value, max_value):
    """
    Compute a histogram of the given field for the given queryset using PostgreSQL's width_bucket function.
    """
    
    # Build histogram from the queryset SQL as a derived table:
    # SELECT width_bucket(subq.<field>, ...) ... FROM (<qs SQL>) AS subq
    
    histogram_sql = f"""
        SELECT
            width_bucket(subq.\"{field}\"::double precision, %(min_bin_value)s, %(max_bin_value)s, %(num_bins)s) AS bucket,
            COUNT(*) AS count
        FROM ({sql_query}) AS subq
        -- Ignore no-change tests; they clutter the chart and obscure actual differences
        WHERE subq.\"{field}\"::double precision <> 0
        GROUP BY bucket
        ORDER BY bucket
    """

    fields['num_bins'] = num_bins
    fields['min_bin_value'] = min_value
    fields['max_bin_value'] = max_value

    with connection.cursor() as cursor:
        cursor.execute(histogram_sql, fields)
        rows = cursor.fetchall()

    count_per_bucket = {row[0]: row[1] for row in rows}

    entries = []

    for bucket in range(num_bins + 2):

        if bucket == 0:
            # underflow bucket
            entries.append({
                "lower_bound": None,
                "upper_bound": min_value,
                "bucket": bucket,
                "count": count_per_bucket.get(bucket, 0),
                "label": f"< {min_value}%"
            })
        elif bucket == num_bins + 1:
            # overflow bucket
            entries.append({
                "lower_bound": max_value,
                "upper_bound": None,
                "bucket": bucket,
                "count": count_per_bucket.get(bucket, 0),
                "label": f"≥ {max_value}%"
            })
        else:
            # regular bucket
            lower_bound = min_value + (max_value - min_value) * (bucket - 1) / num_bins
            upper_bound = min_value + (max_value - min_value) * bucket / num_bins
            entries.append({
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
                "bucket": bucket,
                "count": count_per_bucket.get(bucket, 0),
                "label": f"[ {lower_bound:.1f}% , {upper_bound:.1f}% )"
            })

    return entries


def get_min_average_max(sql_query, field, fields):
    """
    Compute the minimum, average, and maximum of the given field for the given queryset.
    """

    aggregate_query = f"""
        SELECT AVG(subq.\"{field}\"::double precision) AS average
             , MIN(subq.\"{field}\"::double precision) AS minimum
             , MAX(subq.\"{field}\"::double precision) AS maximum
        FROM ({sql_query}) AS subq
    """

    with connection.cursor() as cursor:
        cursor.execute(aggregate_query, fields)
        row = cursor.fetchone()

    return {
        'min': row[1],
        'average': row[0],
        'max': row[2],
    }

