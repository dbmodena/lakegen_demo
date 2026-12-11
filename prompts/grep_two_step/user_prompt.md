Question: {{ question }}
Data catalog: {{ catalog }}
{% if avoid_keywords_str is defined and avoid_keywords_str %}
Commands already tried that led to the wrong tables — do not repeat them:
{{ avoid_keywords_str }}
{% endif %}
{% if hint is defined and hint %}
Feedback from the previous attempt: {{ hint }}
{% endif %}

Write the two grep commands.
