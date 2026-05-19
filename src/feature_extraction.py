def extract_features(query: str):

    query = str(query).lower()

    special_chars = ["'", '"', ";", "-", "#", "=", "(", ")", "*", ","]

    sql_keywords = [
        "select", "union", "drop", "delete", "update", "insert",
        "or", "and", "where", "sleep", "benchmark", "waitfor",
        "create", "exec", "xp_"
    ]

    xss_keywords = [
        "<script>", "alert", "onerror", "onload",
        "<img", "<iframe", "document.cookie",
        "javascript:"
    ]

    return [

        # ---------------- SQL FEATURES ---------------- #

        len(query),

        query.count("'"),

        query.count('"'),

        sum(1 for c in query if c in special_chars),

        sum(1 for word in sql_keywords if word in query),

        int("--" in query or "#" in query or "/*" in query or "*/" in query),

        int(" or " in query),

        int(" and " in query),

        int("1=1" in query or "'a'='a" in query or '"a"="a' in query),

        int("union" in query),

        int(any(x in query for x in ["drop", "delete", "update", "insert", "create"])),

        int(any(x in query for x in ["sleep", "benchmark", "waitfor"])),

        # ---------------- XSS FEATURES ---------------- #

        int("<script>" in query),

        int("alert" in query),

        int("onerror" in query),

        int("onload" in query),

        int("<img" in query),

        int("<iframe" in query),

        int("document.cookie" in query),

        int("javascript:" in query),

        sum(1 for word in xss_keywords if word in query)
    ]