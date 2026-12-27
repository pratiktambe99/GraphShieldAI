# ---- The bucket itself ----
resource "aws_s3_bucket" "data_lake" {
  bucket = "graphshield-data-405912451555"

  tags = {
    Project   = "graphshield"
    ManagedBy = "terraform"
    Phase     = "9"
  }
}

# ---- Keep every old version of every object ----
resource "aws_s3_bucket_versioning" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id

  versioning_configuration {
    status = "Enabled"
  }
}

# ---- Encrypt everything at rest by default ----
resource "aws_s3_bucket_server_side_encryption_configuration" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# ---- Nobody can ever reach this from the internet ----
resource "aws_s3_bucket_public_access_block" "data_lake" {
  bucket = aws_s3_bucket.data_lake.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}