from flask import Flask, render_template, request, redirect, url_for, jsonify, session
import pandas as pd
import pickle
import os
import random
import string
import csv
from datetime import datetime
from sentence_transformers import SentenceTransformer
from functools import wraps
from blockchain_manager import BlockchainManager
from config import Config

app = Flask(__name__)
app.config.from_object(Config)

# Load ML models with error handling
try:
    with open("complaint_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ ML model loaded successfully")
except FileNotFoundError:
    print("❌ complaint_model.pkl not found. Please run train_model.py first")
    model = None

try:
    embedding_model = SentenceTransformer("embedding_model")
    print("✅ Embedding model loaded successfully")
except:
    print("❌ Embedding model loading failed. Using fallback")
    embedding_model = None

try:
    dept_contacts = pd.read_csv("department_contacts.csv")
    print("✅ Department contacts loaded successfully")
except FileNotFoundError:
    print("❌ department_contacts.csv not found. Creating default")
    dept_contacts = pd.DataFrame({
        'Department': ['Water Supply', 'Electricity', 'Roads', 'Sanitation'],
        'Phone': ['+1234567890', '+1234567891', '+1234567892', '+1234567893'],
        'Email': ['water@city.gov', 'power@city.gov', 'roads@city.gov', 'sanitation@city.gov']
    })
    dept_contacts.to_csv("department_contacts.csv", index=False)

try:
    with open("classes.pkl", "rb") as f:
        all_departments = pickle.load(f)
    print("✅ Department classes loaded successfully")
except FileNotFoundError:
    print("❌ classes.pkl not found. Using default departments")
    all_departments = dept_contacts['Department'].tolist()

# Initialize blockchain manager
blockchain_manager = BlockchainManager()

def login_required(f):
    """Decorator to require blockchain wallet login"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'wallet_address' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route("/")
def landing():
    """Landing page for the project"""
    is_logged_in = 'wallet_address' in session
    wallet_address = session.get('wallet_address', '')
    return render_template("landing.html", is_logged_in=is_logged_in, wallet_address=wallet_address)

@app.route("/home")
def home():
    """Home page - redirect to login if not authenticated"""
    if 'wallet_address' not in session:
        return redirect(url_for('login'))
    return render_template("index.html", wallet_address=session['wallet_address'])

@app.route("/login")
def login():
    """Wallet connection page"""
    return render_template("login.html")

@app.route("/api/connect_wallet", methods=["POST"])
def connect_wallet():
    """Handle wallet connection"""
    data = request.get_json()
    wallet_address = data.get('address')
    signature = data.get('signature', '')
    
    # Validate wallet address
    if not blockchain_manager.is_valid_address(wallet_address):
        return jsonify({"success": False, "message": "Invalid wallet address"})
    
    # Store in session
    session['wallet_address'] = wallet_address
    session['authenticated'] = True
    
    return jsonify({
        "success": True, 
        "message": "Wallet connected successfully",
        "address": wallet_address
    })

@app.route("/logout")
def logout():
    """Logout user"""
    session.clear()
    return redirect(url_for('login'))

@app.route("/preview", methods=["POST"])
@login_required
def preview_complaint():
    """Preview complaint before submission"""
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip()
    phone = request.form.get("phone", "").strip()
    address = request.form.get("address", "").strip()
    city = request.form.get("city", "").strip()
    state = request.form.get("state", "").strip()
    zip_code = request.form.get("zip", "").strip()
    complaint = request.form.get("complaint", "").strip()

    # ML prediction with fallback
    if model and embedding_model and complaint:
        try:
            complaint_embedding = embedding_model.encode([complaint])
            predicted_dept = model.predict(complaint_embedding)[0]
        except:
            predicted_dept = "General"
    else:
        predicted_dept = "General"

    # Get department info
    dept_info = dept_contacts[dept_contacts["Department"] == predicted_dept]
    if not dept_info.empty:
        dept_info = dept_info.iloc[0].to_dict()
        # Map 'Contact' column to 'Phone' for template consistency
        if 'Contact' in dept_info:
            dept_info['Phone'] = dept_info['Contact']
    else:
        dept_info = {"Department": predicted_dept, "Phone": "N/A", "Email": "N/A"}

    departments_data = dept_contacts.to_dict(orient="records")

    return render_template(
        "preview.html",
        name=name, email=email, phone=phone, address=address,
        city=city, state=state, zip=zip_code, complaint=complaint,
        dept_info=dept_info, departments_data=departments_data,
        wallet_address=session['wallet_address']
    )

@app.route("/confirm", methods=["POST"])
@login_required
def confirm_complaint():
    """Confirm and submit complaint to blockchain"""
    # Get form data
    complaint_data = {
        'name': request.form.get("name", "").strip(),
        'email': request.form.get("email", "").strip(),
        'phone': request.form.get("phone", "").strip(),
        'address': request.form.get("address", "").strip(),
        'city': request.form.get("city", "").strip(),
        'state': request.form.get("state", "").strip(),
        'zip': request.form.get("zip", "").strip(),
        'complaint': request.form.get("complaint", "").strip()
    }
    
    department = (request.form.get("correct_department") or request.form.get("department", "")).strip()
    
    # Generate reference number
    ref_no = ''.join(random.choices(string.ascii_uppercase + string.digits, k=8))
    
    # Update ML model with feedback if possible
    if model and embedding_model and complaint_data['complaint'] and department:
        try:
            feedback_df = pd.DataFrame([[complaint_data['complaint'], department]], 
                                     columns=["complaint_text", "product"])
            
            # Save to CSV for future training
            if os.path.exists("consumer_complaints.csv"):
                feedback_df.to_csv("consumer_complaints.csv", mode="a", header=False, 
                                 index=False, quoting=csv.QUOTE_MINIMAL)
            else:
                feedback_df.to_csv("consumer_complaints.csv", mode="w", header=True, 
                                 index=False, quoting=csv.QUOTE_MINIMAL)
            
            # Incremental learning
            complaint_embedding = embedding_model.encode([complaint_data['complaint']])
            model.partial_fit(complaint_embedding, [department], classes=all_departments)
            
            # Save updated model
            with open("complaint_model.pkl", "wb") as f:
                pickle.dump(model, f)
        except Exception as e:
            print(f"Error updating ML model: {e}")
    
    # Submit to blockchain
    blockchain_result = blockchain_manager.submit_complaint_to_blockchain(
        ref_no, complaint_data, department, session['wallet_address']  # Pass wallet address
    )
    
    # Save to local CSV as backup with proper wallet address mapping
    file_exists = os.path.exists("complaints.csv")
    df = pd.DataFrame([{
        "Reference No": ref_no,
        "Wallet Address": session['wallet_address'],
        "Name": complaint_data['name'],
        "Email": complaint_data['email'],
        "Phone": complaint_data['phone'],
        "Address": complaint_data['address'],
        "City": complaint_data['city'],
        "State": complaint_data['state'],
        "Zip": complaint_data['zip'],
        "Complaint": complaint_data['complaint'],
        "Department": department,
        "Status": "Submitted",
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Blockchain Status": "Success" if blockchain_result["success"] else "Failed",
        "Transaction Hash": blockchain_result.get("tx_hash", "N/A")
    }])
    
    try:
        df.to_csv("complaints.csv", mode="a", header=not file_exists, 
                  index=False, quoting=csv.QUOTE_MINIMAL)
        print(f"✅ Complaint {ref_no} saved to CSV for wallet {session['wallet_address']}")
    except Exception as e:
        print(f"❌ Error saving to CSV: {e}")
    
    return render_template("confirmation.html", 
                         ref_no=ref_no,
                         blockchain_result=blockchain_result,
                         wallet_address=session['wallet_address'])

@app.route("/track", methods=["GET", "POST"])
@login_required
def track_complaint():
    """Track complaint by reference number"""
    result = None
    blockchain_data = None
    ref_no_prefill = request.args.get('ref_no', '')  # Get ref_no from URL parameter
    
    # Auto-process if ref_no is provided in URL parameter (for direct links)
    if request.method == "GET" and ref_no_prefill:
        ref_no = ref_no_prefill.strip().upper()
        print(f"🔍 Auto-tracking complaint: {ref_no} for wallet: {session['wallet_address']}")
    elif request.method == "POST":
        ref_no = request.form.get("ref_no", "").strip().upper()  # Ensure uppercase
        print(f"🔍 Tracking complaint: {ref_no} for wallet: {session['wallet_address']}")
    else:
        ref_no = None
    
    if ref_no:  # Process the lookup for both GET with ref_no and POST
        
        # Check local CSV first for faster lookup
        local_complaint = None
        if os.path.exists("complaints.csv"):
            try:
                df = pd.read_csv("complaints.csv", quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip")
                # Convert Reference No to string to ensure proper comparison
                df["Reference No"] = df["Reference No"].astype(str)
                # Fill NaN values in Solve Hash column with empty string to avoid float issues
                df["Solve Hash"] = df["Solve Hash"].fillna("")
                
                # Find complaint by reference number and wallet address
                local_complaint = df[
                    (df["Reference No"] == ref_no) & 
                    (df["Wallet Address"].str.lower() == session['wallet_address'].lower())
                ]
                
                if not local_complaint.empty:
                    result = local_complaint.iloc[0].to_dict()
                    print(f"✅ Found complaint in local CSV: {ref_no}")
                else:
                    print(f"❌ Complaint not found in local CSV or wrong owner: {ref_no}")
                    
            except Exception as e:
                print(f"❌ Error reading local complaints: {e}")
        
        # Check blockchain
        blockchain_data = blockchain_manager.get_complaint_from_blockchain(ref_no)
        if blockchain_data:
            print(f"✅ Found complaint on blockchain: {ref_no}")
            # Verify ownership
            is_owner = blockchain_manager.verify_complaint_ownership(ref_no, session['wallet_address'])
            if not is_owner:
                print(f"❌ Wallet {session['wallet_address']} is not owner of complaint {ref_no}")
                result = "not_authorized"
                blockchain_data = None
        else:
            print(f"❌ Complaint not found on blockchain: {ref_no}")
        
        # Determine final result
        if result is None and blockchain_data is None:
            result = "not_found"
        elif result == "not_authorized":
            pass  # Keep as is
        elif blockchain_data and result is None:
            result = "blockchain_only"
    
    return render_template("track.html", 
                         result=result, 
                         blockchain_data=blockchain_data,
                         wallet_address=session['wallet_address'],
                         network_info=blockchain_manager.get_network_info(),
                         ref_no_prefill=ref_no_prefill)

@app.route("/history")
@login_required
def view_history():
    """View user's complaint history with filtering"""
    filter_status = request.args.get('filter', 'all')  # all, processing, resolved
    
    user_complaints = []
    wallet_address = session['wallet_address']
    
    # Initialize default stats to prevent template errors
    stats = {
        'total': 0,
        'processing': 0,
        'resolved': 0
    }
    
    print(f"🔍 Loading history for wallet: {wallet_address}")
    
    # Get complaints from local CSV first (faster)
    if os.path.exists("complaints.csv"):
        try:
            df = pd.read_csv("complaints.csv", quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip")
            # Filter by wallet address (case insensitive)
            user_df = df[df["Wallet Address"].str.lower() == wallet_address.lower()]
            
            if not user_df.empty:
                user_complaints = user_df.to_dict(orient="records")
                # Clean up NaN values
                for complaint in user_complaints:
                    for key, value in complaint.items():
                        if pd.isna(value):
                            complaint[key] = ""
                        elif isinstance(value, float) and str(value) == "nan":
                            complaint[key] = ""
                            
                # Sort by date (newest first)
                user_complaints = sorted(user_complaints, 
                                       key=lambda x: x.get('Date', ''), 
                                       reverse=True)
                print(f"✅ Found {len(user_complaints)} complaints in local CSV")
            else:
                print(f"❌ No complaints found in local CSV for wallet: {wallet_address}")
                
        except Exception as e:
            print(f"❌ Error reading complaints history from CSV: {e}")
    
    # Apply filter before blockchain check
    all_user_complaints = user_complaints.copy()  # Keep original for stats
    
    # Calculate stats first (ensure it's always available)
    stats = {
        'total': len(all_user_complaints),
        'processing': len([c for c in all_user_complaints if c.get('Status') in ['Processing', 'Submitted']]),
        'resolved': len([c for c in all_user_complaints if c.get('Status') in ['Solved', 'Resolved', 'Closed']])
    }
    
    # Now apply filter 
    if filter_status == 'processing':
        user_complaints = [c for c in user_complaints if c.get('Status') in ['Processing', 'Submitted']]
    elif filter_status == 'resolved':
        user_complaints = [c for c in user_complaints if c.get('Status') in ['Solved', 'Resolved', 'Closed']]
    
    # Also try to get from blockchain (as backup/verification)
    try:
        ref_numbers = blockchain_manager.get_user_complaints(wallet_address)
        print(f"📊 Blockchain reports {len(ref_numbers)} complaints for this wallet")
        
        # If we have blockchain data but no local data, create minimal records
        if ref_numbers and not all_user_complaints:
            for ref_no in ref_numbers:
                blockchain_complaint = blockchain_manager.get_complaint_from_blockchain(ref_no)
                if blockchain_complaint:
                    user_complaints.append({
                        "Reference No": ref_no,
                        "Department": blockchain_complaint.get('department', 'Unknown'),
                        "Status": blockchain_complaint.get('status', 'Unknown'),
                        "Date": blockchain_complaint.get('formatted_date', 'Unknown'),
                        "Name": "Blockchain Record",
                        "Complaint": "Details stored on blockchain",
                        "Blockchain Status": "Success"
                    })
    except Exception as e:
        print(f"❌ Error reading from blockchain: {e}")
    
    print(f"📋 Returning {len(user_complaints)} complaints for history view")
    
    return render_template("history.html", 
                         complaints=user_complaints,
                         wallet_address=wallet_address,
                         network_info=blockchain_manager.get_network_info(),
                         stats=stats,
                         filter_status=filter_status)

@app.route("/api/blockchain_status")
@login_required
def blockchain_status():
    """API endpoint to check blockchain connection status"""
    return jsonify({
        "connected": blockchain_manager.is_connected(),
        "contract_address": Config.CONTRACT_ADDRESS,
        "user_address": session.get('wallet_address')
    })

@app.route("/mark_solved", methods=["POST"])
@login_required
def mark_complaint_solved():
    """Mark complaint as solved with CAPTCHA verification"""
    data = request.get_json()
    ref_no = data.get('ref_no', '').strip().upper()
    captcha_text = data.get('captcha_text', '').strip()
    expected_captcha = data.get('expected_captcha', '').strip()
    
    # Verify CAPTCHA
    if captcha_text.lower() != expected_captcha.lower():
        return jsonify({"success": False, "message": "CAPTCHA verification failed"})
    
    # Mark as solved on blockchain
    blockchain_result = blockchain_manager.mark_complaint_as_solved(ref_no, session['wallet_address'])
    
    if blockchain_result["success"]:
        # Update local CSV
        try:
            if os.path.exists("complaints.csv"):
                df = pd.read_csv("complaints.csv", quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip")
                
                # Add Solve Hash column if it doesn't exist
                if "Solve Hash" not in df.columns:
                    df["Solve Hash"] = ""
                
                # Update status and solve hash for this complaint
                mask = (df["Reference No"].astype(str) == ref_no) & \
                       (df["Wallet Address"].str.lower() == session['wallet_address'].lower())
                df.loc[mask, "Status"] = "Solved"
                df.loc[mask, "Solve Hash"] = blockchain_result.get("tx_hash", "")
                df.to_csv("complaints.csv", index=False, quoting=csv.QUOTE_MINIMAL)
                print(f"✅ Updated complaint {ref_no} status to Solved in local CSV")
        except Exception as e:
            print(f"❌ Error updating local CSV: {e}")
        
        return jsonify({
            "success": True, 
            "message": "Complaint marked as solved successfully!",
            "tx_hash": blockchain_result.get("tx_hash"),
            "explorer_url": blockchain_result.get("explorer_url")
        })
    else:
        return jsonify({
            "success": False, 
            "message": blockchain_result.get("message", "Failed to mark as solved")
        })

@app.route("/all_complaints")
@login_required
def all_complaints():
    """View all complaints from all users with filters"""
    department_filter = request.args.get('department', 'all')
    status_filter = request.args.get('status', 'all')
    search_query = request.args.get('search', '').strip()
    
    all_complaints = []
    
    # Load all complaints from CSV
    if os.path.exists("complaints.csv"):
        try:
            df = pd.read_csv("complaints.csv", quoting=csv.QUOTE_MINIMAL, on_bad_lines="skip")
            
            # Handle NaN values and ensure proper data types
            df = df.fillna("")  # Replace NaN with empty strings
            df["Wallet Address"] = df["Wallet Address"].astype(str).replace('nan', '')
            df["Department"] = df["Department"].astype(str)
            df["Status"] = df["Status"].astype(str)
            df["Blockchain Status"] = df["Blockchain Status"].astype(str)
            
            # Only show blockchain-verified complaints (exclude Legacy and Failed)
            df = df[df["Blockchain Status"] == "Success"]
            
            # Keep original unfiltered data for stats calculation
            original_df = df.copy()  # Keep original for stats calculation
            
            # Apply search filter for transaction hash
            if search_query:
                # Normalize search query - remove 0x prefix if present for flexible search
                search_clean = search_query.strip()
                if search_clean.startswith("0x"):
                    search_clean = search_clean[2:]
                
                # Search in Transaction Hash and Solve Hash columns (both with and without 0x prefix)
                search_mask = (
                    df["Transaction Hash"].astype(str).str.contains(search_clean, case=False, na=False) |
                    df.get("Solve Hash", pd.Series(dtype=str)).astype(str).str.contains(search_clean, case=False, na=False)
                )
                df = df[search_mask]
            
            # Apply filters
            if department_filter != 'all':
                df = df[df["Department"] == department_filter]
            
            if status_filter != 'all':
                if status_filter == 'processing':
                    df = df[df["Status"].isin(["Processing", "Submitted"])]
                elif status_filter == 'resolved':
                    df = df[df["Status"].isin(["Solved", "Resolved", "Closed"])]
                else:
                    df = df[df["Status"] == status_filter]
            
            # Convert to list and sort by date
            all_complaints = df.to_dict(orient="records")
            
            # Clean up NaN values in all complaints
            for complaint in all_complaints:
                for key, value in complaint.items():
                    if pd.isna(value):
                        complaint[key] = ""
                    elif isinstance(value, float) and str(value) == "nan":
                        complaint[key] = ""
                        
            all_complaints = sorted(all_complaints, 
                                  key=lambda x: x.get('Date', ''), 
                                  reverse=True)
                                  
            print(f"✅ Found {len(all_complaints)} complaints (filtered)")
            
        except Exception as e:
            print(f"❌ Error reading all complaints: {e}")
    
    # Get unique departments for filter
    all_departments = dept_contacts['Department'].tolist() if not dept_contacts.empty else []
    
    # Get complaint statistics from original unfiltered data (before search and status filters)
    if 'original_df' in locals() and not original_df.empty:
        # For stats, only apply department filter (not search or status filters)
        stats_df = original_df.copy()
        if department_filter != 'all':
            stats_df = stats_df[stats_df["Department"] == department_filter]
            
        stats = {
            'total': len(stats_df),
            'processing': len(stats_df[stats_df["Status"].isin(["Processing", "Submitted"])]),
            'resolved': len(stats_df[stats_df["Status"].isin(["Solved", "Resolved", "Closed"])])
        }
    else:
        stats = {
            'total': 0,
            'processing': 0,
            'resolved': 0
        }
    
    return render_template("all_complaints.html", 
                         complaints=all_complaints,
                         departments=all_departments,
                         selected_department=department_filter,
                         selected_status=status_filter,
                         search_query=search_query,
                         stats=stats,
                         wallet_address=session['wallet_address'])

@app.route("/api/generate_captcha")
def generate_captcha():
    """Generate simple text CAPTCHA"""
    import random
    import string
    
    # Generate random 5-character string
    captcha_text = ''.join(random.choices(string.ascii_uppercase + string.digits, k=5))
    
    return jsonify({"captcha": captcha_text})

if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    os.makedirs('contracts', exist_ok=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000)