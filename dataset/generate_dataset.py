"""
generate_dataset.py
--------------------
One-off helper script used to build dataset/tickets.csv.
Not part of the production pipeline (train.py / predict.py / app.py never
import this) — kept only for transparency/reproducibility of the dummy data.

Combines a hand-written "seed" set of realistic tickets with a larger,
template-based generation step (varied subjects/bodies per category) so the
final dataset has enough examples per class for a reliable train/test split.
"""

import csv
import random

random.seed(42)

SEED_TICKETS = [
    # ---------------- Billing (15) ----------------
    ("Payment failed for my subscription", "Hi team, I tried to renew my annual plan today but the payment failed twice even though my card has sufficient balance. Please help me complete the transaction as soon as possible.", "Billing"),
    ("Double charge on my credit card", "I was charged twice for the same invoice this month. My bank statement shows two identical deductions of $49.99 on the same day. Please refund the duplicate charge.", "Billing"),
    ("Invoice not received for June", "I have not received the invoice for June billing cycle in my email. Could you please resend it or share a PDF copy for our accounting records?", "Billing"),
    ("Refund request for cancelled plan", "I cancelled my subscription last week but I was still billed for the next cycle. I would like a full refund for this incorrect charge urgently.", "Billing"),
    ("Unable to update payment method", "Every time I try to add a new debit card to my account the page shows an error and the payment method does not get saved. This is blocking my renewal.", "Billing"),
    ("Wrong amount charged on upgrade", "I upgraded from the basic to the pro plan but was charged the full price instead of the prorated amount. Please correct the billing and adjust the difference.", "Billing"),
    ("GST invoice required for company", "We need a GST compliant invoice with our company details for the last three payments made from our corporate account. Please share at the earliest.", "Billing"),
    ("Subscription auto renewed without consent", "My subscription was auto renewed for another year without any prior notification. I did not want to continue and would like this charge reversed.", "Billing"),
    ("Coupon code not applying at checkout", "I have a valid discount coupon but it is not applying at the checkout page. The final price still shows the original amount without any deduction.", "Billing"),
    ("Payment failed - server down for gateway", "The payment gateway seems to be down, my payment failed with a server error and my card was still debited. This is critical, please resolve asap.", "Billing"),
    ("Downgrade plan and partial refund", "I would like to downgrade my current plan to the free tier and request a partial refund for the unused days remaining in this billing cycle.", "Billing"),
    ("Billing address incorrect on invoice", "The billing address printed on my last two invoices is outdated. Please update it to our new office address and reissue the invoices.", "Billing"),
    ("Annual plan discount not reflected", "I purchased the annual plan during the sale but the 20 percent discount was not reflected in the final invoice amount. Please check and adjust.", "Billing"),
    ("Card declined during renewal", "My subscription renewal payment was declined even though I confirmed with my bank that funds are available. Please assist with resolving this billing error.", "Billing"),
    ("Need old invoices for tax filing", "For tax filing purposes I need copies of all invoices from the last financial year. Could you please export and email them to me?", "Billing"),

    # ---------------- Technical (15) ----------------
    ("App crashing on launch", "The mobile app crashes immediately every time I try to open it after the latest update. I have tried reinstalling it twice but the error persists.", "Technical"),
    ("Login not working after password reset", "After resetting my password I am unable to log in, the system keeps saying invalid credentials even though I am using the new password correctly.", "Technical"),
    ("API returning 500 error", "Our integration with your API started returning a 500 internal server error since this morning. This is blocking our production workflow, please check urgently.", "Technical"),
    ("Dashboard not loading data", "The analytics dashboard has been stuck on a loading spinner for the past hour and none of the charts are rendering any data.", "Technical"),
    ("File upload feature not working", "Whenever I try to upload a document larger than 5 MB the upload fails with an unknown error and no progress is shown.", "Technical"),
    ("Server down since morning", "Our production server has been down since 9 AM and none of our customers can access the platform. This is a critical outage, please fix immediately.", "Technical"),
    ("Two factor authentication not sending OTP", "I enabled two factor authentication but I am not receiving the OTP code via SMS or email, so I am completely locked out of my account.", "Technical"),
    ("Website showing blank page", "The main website is showing a completely blank white page in Chrome and Firefox, but works fine in Safari. Please investigate this error.", "Technical"),
    ("Sync issue between mobile and web app", "Data entered on the mobile app is not syncing with the web dashboard. Changes made on one device are not reflected on the other at all.", "Technical"),
    ("Export to PDF feature broken", "The export to PDF button generates a corrupted file that cannot be opened. This used to work fine last week before the update.", "Technical"),
    ("Critical bug causing data loss", "We discovered a critical bug where records get silently deleted after editing them twice. This is causing data loss for our team, please treat as urgent.", "Technical"),
    ("Slow performance on reports page", "The reports page takes over two minutes to load and often times out with an error, especially when filtering by custom date ranges.", "Technical"),
    ("Integration webhook not working", "The webhook we configured for order updates has stopped firing since yesterday and our system is not receiving any event notifications.", "Technical"),
    ("Unable to reset password - link expired", "The password reset link sent to my email says expired immediately after I click it, even though I opened it within a minute of receiving it.", "Technical"),
    ("Application error asap - checkout broken", "Customers are reporting an application error on the checkout page and are not able to complete purchases. Need this fixed asap as we are losing sales.", "Technical"),

    # ---------------- HR (15) ----------------
    ("Query about leave balance", "Could you please let me know my current annual leave balance for this year? I want to plan a short vacation next month.", "HR"),
    ("Delay in salary credit", "My salary for this month has not been credited yet even though today is the usual payment date. Could you please check with the finance team?", "HR"),
    ("Request for employment verification letter", "I need an employment verification letter for a visa application. Could HR please issue this letter with my designation and joining date?", "HR"),
    ("Maternity leave policy clarification", "I would like to understand the company's maternity leave policy including duration and whether it can be extended with unpaid leave.", "HR"),
    ("Issue with reimbursement claim", "I submitted my travel reimbursement claim three weeks ago but have not received any update or payment. Please check the status urgently.", "HR"),
    ("Onboarding documents not received", "As a new joiner I have not yet received the onboarding documents and offer letter copy that were promised during my orientation session.", "HR"),
    ("Request to update bank details", "I recently changed my bank account and need to update my salary account details in the payroll system. Please guide me on the process.", "HR"),
    ("Complaint regarding workplace harassment", "I want to formally report an incident of inappropriate behavior from a colleague during a recent meeting and request a confidential discussion with HR.", "HR"),
    ("PF withdrawal process query", "Could you please explain the process and required documents for withdrawing my provident fund after resignation from the company?", "HR"),
    ("Performance appraisal cycle dates", "When will this year's performance appraisal cycle begin and by when should self assessment forms be submitted to managers?", "HR"),
    ("Request for work from home approval", "I would like to request approval to work from home for two weeks due to a family medical emergency. Please advise on the approval process.", "HR"),
    ("Resignation acceptance and notice period", "I have submitted my resignation letter and would like confirmation on my last working day and the notice period buyout policy if applicable.", "HR"),
    ("Health insurance card not received", "It has been over a month since I joined and I still have not received my health insurance card or policy number from the HR team.", "HR"),
    ("Payslip download issue", "I am unable to download my payslip for the last two months from the employee portal, it shows a page not found error every time.", "HR"),
    ("Transfer request to another branch", "I would like to request an internal transfer to our Chennai branch due to personal reasons and wanted to know the process and timeline involved.", "HR"),

    # ---------------- General (15) ----------------
    ("General inquiry about product features", "I am considering your product for my small business and wanted to know if it supports multi-user access and role based permissions.", "General"),
    ("Feedback on customer support experience", "I just wanted to share that my recent interaction with your support team was excellent and the issue was resolved very quickly, thank you.", "General"),
    ("Question about data privacy policy", "Could you please clarify how customer data is stored and whether it is shared with any third party services as per your privacy policy?", "General"),
    ("Request for product demo", "We are evaluating your platform for our organization and would like to schedule a live product demo with your sales team next week.", "General"),
    ("Suggestion for new feature", "It would be great if the app supported dark mode and offline access, as many of our field staff work in areas with poor connectivity.", "General"),
    ("How to change account email address", "I would like to know the steps required to change the email address linked to my account without losing any of my saved data.", "General"),
    ("Inquiry about enterprise pricing", "Could you share detailed pricing information for the enterprise plan including any volume discounts available for teams above 100 users?", "General"),
    ("Availability of mobile application", "Is your platform available as a native mobile application for both Android and iOS, or is it accessible only through the web browser?", "General"),
    ("Request for partnership opportunity", "Our company is interested in exploring a potential partnership or reseller agreement with your organization, who should we reach out to?", "General"),
    ("Clarification on terms of service update", "I noticed the terms of service were recently updated and wanted to understand what specific changes were made compared to the previous version.", "General"),
    ("Thank you note for great service", "Just wanted to send a quick note to say thank you for the smooth onboarding experience, your team made the transition very easy for us.", "General"),
    ("Query about supported browsers", "Which web browsers and versions are officially supported by your platform? We want to ensure compatibility before rolling this out company wide.", "General"),
    ("Information on data export options", "Before committing to your service long term, we would like to know what data export options are available if we ever need to migrate elsewhere.", "General"),
    ("Newsletter subscription query", "I would like to subscribe to your product newsletter to stay updated on new releases and feature announcements, how can I sign up?", "General"),
    ("Request for training materials", "Could you share any training videos, guides, or documentation that would help our new team members get up to speed with the platform quickly?", "General"),
]



# --------------------------------------------------------------------------- #
# Template-based augmentation (adds volume + variety per category)
# --------------------------------------------------------------------------- #
BILLING_SUBJECTS = [
    "Billing discrepancy on my account", "Question about my latest invoice",
    "Overcharged on monthly subscription", "Need help with a refund",
    "Payment method update issue", "Subscription renewal charge query",
    "Incorrect tax applied to invoice", "Credit note not received",
    "Proration amount looks wrong", "Trial converted to paid unexpectedly",
]
BILLING_BODIES = [
    "I noticed an unexpected charge of {amount} on my account statement this cycle and would like an explanation for the billing discrepancy.",
    "My invoice for this month shows an amount higher than my usual plan price of {amount}. Could you please review and correct the billing?",
    "I was charged {amount} for a feature I never subscribed to. Please investigate and process a refund at your earliest convenience.",
    "The payment gateway keeps rejecting my card while trying to pay the outstanding balance of {amount}. Please help resolve this billing issue.",
    "My free trial converted into a paid plan and I was billed {amount} without any prior confirmation email. I would like this reviewed.",
    "Could you please send me a corrected invoice? The tax component on the {amount} charge does not match our applicable tax rate.",
    "I cancelled my plan but I can still see a pending charge of {amount} scheduled for next week. Please cancel this billing entry.",
    "Our finance team is asking for a GST invoice for the {amount} payment made last week for account reconciliation purposes.",
]

TECHNICAL_SUBJECTS = [
    "Cannot access my account", "App freezing on the home screen",
    "Bug in the reporting module", "Search feature returning no results",
    "Notification emails not arriving", "Integration failing silently",
    "Page throwing a 404 error", "Mobile app logging me out repeatedly",
    "Attachment upload keeps failing", "Dashboard widgets not rendering",
]
TECHNICAL_BODIES = [
    "Since the latest update, the {module} keeps freezing and I have to force close the application every time I open it.",
    "The {module} is throwing an unexpected error whenever I try to save changes, and no data gets stored on the backend.",
    "I am getting a 500 server error on the {module} page since this morning, and this is currently blocking our whole team.",
    "The {module} suddenly stopped working after the recent deployment and now shows a blank screen with no error message.",
    "Our automated tests show that the {module} API endpoint is returning malformed JSON, breaking our downstream integration.",
    "I keep getting logged out of the {module} every few minutes, which makes it impossible to complete any long task.",
    "The {module} feature that used to work fine last week is now completely broken and returns a critical application error.",
    "Uploading files to the {module} fails every single time with a generic network error, even on a stable connection.",
]
TECH_MODULES = ["dashboard", "reporting module", "search feature", "mobile app",
                 "notifications system", "integration service", "file upload tool",
                 "analytics page", "billing sync module", "user profile page"]

HR_SUBJECTS = [
    "Question about my leave application", "Payroll query for this month",
    "Need help with benefits enrollment", "Clarification on company policy",
    "Request for HR letter", "Issue with attendance record",
    "Query about probation period", "Request for shift change",
    "Concern about team conflict", "Update needed to personal records",
]
HR_BODIES = [
    "Could you please confirm the status of my {topic} request that I submitted last week through the employee portal?",
    "I have a question regarding the company's {topic} policy and would like to understand it in more detail before making a decision.",
    "My {topic} record on the HR portal appears to be incorrect and does not match what I actually submitted for this month.",
    "I would like to formally request an update to my {topic} details as some information on file is outdated.",
    "Could HR please clarify the timeline and required approvals for processing my {topic} request?",
    "I recently had a concern related to {topic} and would appreciate a confidential conversation with someone from HR.",
    "As per my {topic}, I wanted to check if there is any pending documentation still required from my end.",
    "Please advise on the next steps for my {topic}, as I have not received any update in the past two weeks.",
]
HR_TOPICS = ["leave balance", "payroll", "health insurance enrollment", "performance review",
             "employment verification", "attendance", "probation confirmation",
             "shift schedule", "workplace concern", "personal record update"]

GENERAL_SUBJECTS = [
    "Question about your services", "Feedback on recent experience",
    "Inquiry before signing up", "Request for more information",
    "Compatibility question", "Query about company policies",
    "Suggestion for improvement", "General question about the platform",
    "Interested in learning more", "Follow up on earlier conversation",
]
GENERAL_BODIES = [
    "I wanted to reach out and ask a general question about {topic} before deciding whether your platform is the right fit for us.",
    "Just sharing some feedback about {topic} — overall the experience has been positive and we appreciate the support so far.",
    "Could you provide more details about {topic}? We are comparing a few options and want to make an informed decision.",
    "I'm curious to know more about {topic} and whether it would be suitable for a team of our size.",
    "We had a great experience with {topic} recently and wanted to pass along our thanks to the team.",
    "Is there any documentation available that explains {topic} in more depth? A quick pointer would be appreciated.",
    "I have a suggestion related to {topic} that I think could improve the overall experience for other users too.",
    "Following up on our earlier conversation about {topic}, do you have any updates you could share with us?",
]
GENERAL_TOPICS = ["pricing plans", "data privacy", "mobile availability", "customer support",
                  "product roadmap", "integration options", "training resources",
                  "enterprise features", "onboarding process", "partnership opportunities"]


def _generate_billing(n: int) -> list:
    amounts = ["$19.99", "$49.00", "$99.50", "$149.00", "$29.99", "$249.00"]
    rows = []
    for _ in range(n):
        subject = random.choice(BILLING_SUBJECTS)
        body = random.choice(BILLING_BODIES).format(amount=random.choice(amounts))
        rows.append((subject, body, "Billing"))
    return rows


def _generate_technical(n: int) -> list:
    rows = []
    for _ in range(n):
        subject = random.choice(TECHNICAL_SUBJECTS)
        body = random.choice(TECHNICAL_BODIES).format(module=random.choice(TECH_MODULES))
        rows.append((subject, body, "Technical"))
    return rows


def _generate_hr(n: int) -> list:
    rows = []
    for _ in range(n):
        subject = random.choice(HR_SUBJECTS)
        body = random.choice(HR_BODIES).format(topic=random.choice(HR_TOPICS))
        rows.append((subject, body, "HR"))
    return rows


def _generate_general(n: int) -> list:
    rows = []
    for _ in range(n):
        subject = random.choice(GENERAL_SUBJECTS)
        body = random.choice(GENERAL_BODIES).format(topic=random.choice(GENERAL_TOPICS))
        rows.append((subject, body, "General"))
    return rows


def build_full_dataset(extra_per_category: int = 30) -> list:
    """Combine hand-written seed tickets with generated template tickets."""
    rows = list(SEED_TICKETS)
    rows += _generate_billing(extra_per_category)
    rows += _generate_technical(extra_per_category)
    rows += _generate_hr(extra_per_category)
    rows += _generate_general(extra_per_category)

    # Deduplicate exact (subject, body) pairs while preserving order
    seen = set()
    deduped = []
    for row in rows:
        key = (row[0], row[1])
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    random.shuffle(deduped)
    return deduped


def main() -> None:
    """Write the combined ticket set to dataset/tickets.csv."""
    all_tickets = build_full_dataset(extra_per_category=30)
    with open("tickets.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject", "body", "category"])
        writer.writerows(all_tickets)
    print(f"Wrote {len(all_tickets)} tickets to tickets.csv")


if __name__ == "__main__":
    main()
