"""Paddy sowing seasons of Tamil Nadu, drawn as a 12-month calendar.

Source: https://agritech.tnau.ac.in/expert_system/paddy/season.html
"""
from datetime import date

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# season name -> (sowing months, duration in days)
SEASONS = {
    "Navarai": ([12, 1], "below 120"),
    "Sornavari": ([4, 5], "below 120"),
    "Kar": ([5, 6], "below 120"),
    "Kuruvai": ([6, 7], "below 120"),
    "Early Samba": ([7, 8], "130 to 135"),
    "Samba": ([8], "130 to 135, or above 150"),
    "Late Samba, Thaladi, Pishanam": ([9, 10], "130 to 135"),
    "Late Thaladi": ([10, 11], "115 to 120"),
}


def seasons_now():
    """Names of the seasons that are sown this month."""
    return [name for name, (months, _) in SEASONS.items() if date.today().month in months]


def calendar_html():
    """One row per season, one cell per month. Sowing months are filled in."""
    this_month = date.today().month

    def cell(month, months):
        classes = "cell" + (" sow" if month in months else "") + (" now" if month == this_month else "")
        return f'<span class="{classes}"></span>'

    head = "".join(
        f'<span class="month{" now" if number == this_month else ""}">{name}</span>'
        for number, name in enumerate(MONTHS, 1)
    )
    rows = "".join(
        f'<span class="season">{name}<small>{days} days</small></span>'
        + "".join(cell(month, months) for month in range(1, 13))
        for name, (months, days) in SEASONS.items()
    )
    return f'<div class="calendar-scroll"><div class="calendar"><span></span>{head}{rows}</div></div>'
