#!/usr/bin/env python3
"""
AES Key and Secret Key Generator
Generates secure random keys for the Philippine Banknote Recognition System.
Run this script to generate new keys: python generate_keys.py
"""

import os
import base64

if __name__ == "__main__":
    # Generate 32-byte AES key (256 bits)
    aes_key = base64.b64encode(os.urandom(32)).decode()
    
    # Generate 16-byte AES IV (128 bits)
    aes_iv = base64.b64encode(os.urandom(16)).decode()
    
    # Generate 32-byte secret key for Flask (64 hex characters)
    secret_key = os.urandom(32).hex()
    
    print("=" * 70)
    print("GENERATED KEYS FOR PHILIPPINE BANKNOTE RECOGNITION SYSTEM")
    print("=" * 70)
    print()
    print("Add these to your .env file:")
    print()
    print(f"AES_KEY={aes_key}")
    print(f"AES_IV={aes_iv}")
    print(f"SECRET_KEY={secret_key}")
    print()
    print("=" * 70)
    print("IMPORTANT: Keep these keys secure and never commit them to version control!")
    print("=" * 70)
