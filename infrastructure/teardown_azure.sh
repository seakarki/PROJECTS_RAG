# cat > infrastructure/teardown_azure.sh <<'EOF'
#!/bin/bash
set -euo pipefail

RESOURCE_GROUPS=(
  "rg-projects-rag-dev"
  "rg-projects-rag-east"
)

echo "Azure resources scheduled for cleanup:"
for RG in "${RESOURCE_GROUPS[@]}"; do
  if az group exists --name "$RG" | grep -q true; then
    echo ""
    echo "Resource group: $RG"
    az resource list \
      --resource-group "$RG" \
      --query "[].{Name:name, Type:type, Location:location}" \
      --output table
  fi
done

echo ""
read -r -p "Delete these resource groups and ALL their resources? (yes/no): " CONFIRM

if [[ "$CONFIRM" != "yes" ]]; then
  echo "Cleanup cancelled."
  exit 0
fi

for RG in "${RESOURCE_GROUPS[@]}"; do
  if az group exists --name "$RG" | grep -q true; then
    echo "Deleting $RG..."
    az group delete --name "$RG" --yes --no-wait
  fi
done

echo "Deletion requests submitted."

# chmod +x infrastructure/teardown_azure.sh
#az group exists --name rg-projects-rag-dev