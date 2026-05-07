"""Module d'utilitaires."""

from typing import Optional, Dict


def parse_cookies_string(cookies_str: Optional[str]) -> Optional[Dict[str, str]]:
    """Convert a cookie string to a dictionary for requests library"""
    if not cookies_str or not cookies_str.strip():
        return None
    
    cookies_dict = {}
    cookie_pairs = cookies_str.split(';')
    for pair in cookie_pairs:
        pair = pair.strip()
        if '=' in pair:
            key, value = pair.split('=', 1)
            cookies_dict[key.strip()] = value.strip()
    
    return cookies_dict if cookies_dict else None


def parse_data_string(data_str: Optional[str]) -> Optional[Dict[str, str]]:
    """Convert a data string to a dictionary for requests library"""
    if not data_str or not data_str.strip():
        return None
    
    # Simple key=value parsing for data
    data_dict = {}
    data_pairs = data_str.split('&')
    for pair in data_pairs:
        pair = pair.strip()
        if '=' in pair:
            key, value = pair.split('=', 1)
            data_dict[key.strip()] = value.strip()
    
    return data_dict if data_dict else None


def parse_headers_string(headers_str: Optional[str]) -> Optional[Dict[str, str]]:
    """Convert a headers string to a dictionary for requests library"""
    if not headers_str or not headers_str.strip():
        return None
    
    # Simple key:value parsing for headers
    headers_dict = {}
    header_lines = headers_str.split('\n')
    for line in header_lines:
        line = line.strip()
        if ':' in line:
            key, value = line.split(':', 1)
            headers_dict[key.strip()] = value.strip()
    
    return headers_dict if headers_dict else None