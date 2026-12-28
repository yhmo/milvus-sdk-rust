// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions
// and limitations under the License.

//! Demonstrates a conditional upsert guarded by a version column.

mod utils;

use milvus::v2 as sdk;
use milvus::v2::prelude::*;
use serde_json::json;
use utils::*;

const COLLECTION: &str = "RUST_V2_CONDITIONAL_UPSERT";
const PRIMARY: &str = "pk";
const VERSION: &str = "version";
const VECTOR: &str = "vector";
const TEXT: &str = "text";
const DIMENSION: usize = 4;

#[tokio::main]
async fn main() -> Result<()> {
    let client = client().await?;
    utils::drop_collection(&client, COLLECTION).await;

    let schema = CollectionSchema::new()
        .add_field(
            FieldSchema::new()
                .name(PRIMARY)
                .data_type(DataType::Int64)
                .primary_key(true),
        )
        .add_field(FieldSchema::new().name(VERSION).data_type(DataType::Int64))
        .add_field(
            FieldSchema::new()
                .name(VECTOR)
                .data_type(DataType::FloatVector)
                .dimension(DIMENSION as u32),
        )
        .add_field(
            FieldSchema::new()
                .name(TEXT)
                .data_type(DataType::VarChar)
                .max_length(100),
        );
    client
        .create_collection(
            sdk::request::collection::CreateCollectionRequest::builder()
                .collection_name(COLLECTION)
                .schema(schema)
                .build()?,
        )
        .await?;
    client
        .create_index(
            sdk::request::index::CreateIndexRequest::builder()
                .collection_name(COLLECTION)
                .index_params(vec![IndexParam::new()
                    .field_name(VECTOR)
                    .index_type(IndexType::Hnsw)
                    .metric_type(MetricType::L2)])
                .build()?,
        )
        .await?;
    client
        .load_collection(
            sdk::request::collection::LoadCollectionRequest::builder()
                .collection_name(COLLECTION)
                .build()?,
        )
        .await?;

    // Seed one row with version 1.
    client
        .insert(
            InsertRequest::builder()
                .collection_name(COLLECTION)
                .rows(vec![json!({
                    PRIMARY: 1,
                    VERSION: 1,
                    VECTOR: utils::float_vector(DIMENSION),
                    TEXT: "first write".to_owned(),
                })])
                .build()?,
        )
        .await?;

    // A stale write (version 0) must be rejected by the `gt` condition.
    let stale = client
        .upsert(
            UpsertRequest::builder()
                .insert(
                    InsertRequest::builder()
                        .collection_name(COLLECTION)
                        .rows(vec![json!({
                            PRIMARY: 1,
                            VERSION: 0,
                            VECTOR: utils::float_vector(DIMENSION),
                            TEXT: "stale write".to_owned(),
                        })])
                        .build()?,
                )
                .write_condition(
                    WriteCondition::new()
                        .field(VERSION)
                        .op(WriteConditionOp::Gt),
                )
                .build()?,
        )
        .await?;
    println!("stale write upsert_count = {}", stale.upsert_count());

    // A newer write (version 2) passes the condition and updates the row.
    let fresh = client
        .upsert(
            UpsertRequest::builder()
                .insert(
                    InsertRequest::builder()
                        .collection_name(COLLECTION)
                        .rows(vec![json!({
                            PRIMARY: 1,
                            VERSION: 2,
                            VECTOR: utils::float_vector(DIMENSION),
                            TEXT: "fresh write".to_owned(),
                        })])
                        .build()?,
                )
                .write_condition(WriteCondition::new().field(VERSION))
                .build()?,
        )
        .await?;
    println!("fresh write upsert_count = {}", fresh.upsert_count());
    println!("succeeded_indices = {:?}", fresh.succeeded_indices());

    let response = client
        .query(
            QueryRequest::builder()
                .collection_name(COLLECTION)
                .filter(format!("{PRIMARY} == 1"))
                .output_fields([PRIMARY, VERSION, TEXT])
                .build()?,
        )
        .await?;
    utils::print_query_results(response.results())?;

    utils::drop_collection(&client, COLLECTION).await;
    Ok(())
}
